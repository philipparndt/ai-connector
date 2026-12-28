//go:build darwin && arm64

package llm

// Qwen4's decoder on MLX, after mlx-lm's qwen4_exp (MIT) and SGLang's qwen4_exp_mtp (Apache-2.0):
//
//   - Hyper-connections: the residual is hc streams of the hidden size. Before each block a gate mixes them into
//     the block's input (a low-rank map of the normed streams); the block's output is added back to every stream,
//     scaled per stream. A last gate (the mixer) merges them for the head — there is no final norm.
//   - The attention layers pick, per query, the key blocks (4 tokens each) an indexer scores highest — 2048 tokens
//     out of any context — plus the query's own block. Here the pick is a mask on the attention over all keys:
//     the same result as reading only the picked keys.
//   - One layer adds a per-layer embedding (PLE): hashed 2- and 3-grams of the tokens look rows up in large tables,
//     gated by the streams, then a short dilated convolution.
//   - The gated delta-net layers are Qwen3.5's with a sigmoid output gate; the MoE is Qwen3.5's with the router in
//     float32.
//   - The multi-token-prediction head (MTP): one more attention layer that reads the streams at position t and the
//     embedding of token t+1 and predicts token t+2 — the draft the model checks in its next step (spec_darwin_arm64.go).

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"

	"github.com/philipparndt/ai-connector/internal/mlx"
)

// hcGate is a hyper-connection gate: it mixes the hc streams into one input (and, for a block, says how much of the
// block's output each stream gets).
type hcGate struct {
	norm     array  // [hc·d] the per-stream RMSNorm's weight
	down, up linear // hc·d → lowrank (+hc: the inject, merged); lowrank → hc·d
	inject   linear // hc·d → hc (the checkpoint's block_inject_weight; else merged into down)
	merged   bool
}

type indexer struct {
	qk           linear // d → (heads + 1)·Di
	qNorm, kNorm array
}

// pleLayer is the per-layer embedding of a PLE layer.
type pleLayer struct {
	hash                       ngramHash
	mults, sizes               array    // int64 [n], [heads]
	tables                     []linear // one quantised table per head (rows: the hash's rows)
	key, value                 linear
	normKey, normQuery, normCv array
	conv                       array // [hc·d, K, 1] depthwise, dilated by n
	dil, stateLen              int
}

// mtpHead is the multi-token-prediction head.
type mtpHead struct {
	fcEmb, fcHidden     linear
	normEmb, normHidden array // RMSNorm weights over d and over all hc·d
	layer               layer
	mixer               *hcGate
}

// wire4 wires Qwen4's layers. The checkpoint is mlx-lm's layout ("model.", the norms folded, per-head n-gram
// tables) or mlx-vlm's ("language_model.model.", the norms as w for a 1 + w scale, the n-gram table in equal row
// shards with a scale); the MTP head's weights are "mtp.".
func (md *model) wire4() error {
	c := md.cfg
	prefix, head := "model.", "lm_head"
	if _, ok := md.weights["language_model.model.embed_tokens.weight"]; ok {
		prefix, head = "language_model.model.", "language_model.lm_head"
	}
	fold := false
	for k := range md.weights {
		if strings.HasPrefix(k, "language_model.") && strings.Contains(k, ".ngram_embedding.shards.") {
			fold = true
			break
		}
	}
	missing := []string{}
	get := func(name string) array {
		a, ok := md.weights[name]
		if !ok {
			missing = append(missing, name)
		}
		return a
	}
	keep := func(name string, a array) array {
		k := mlx.Keep(a)
		if old, ok := md.weights[name]; ok {
			mlx.Free(old)
		}
		md.weights[name] = k
		return k
	}
	// norm is a norm weight stored as w for 1 + w (Gemma's RMSNorm): folded once
	norm := func(name string) array {
		w := get(name)
		if !fold || !w.Valid() {
			return w
		}
		return keep(name, mlx.Add(w, mlx.AsType(mlx.Float(1), w.Dtype())))
	}
	lin := func(path string) linear {
		l := linear{w: get(path + ".weight")}
		if s, ok := md.weights[path+".scales"]; ok {
			l.scales, l.biases = s, md.weights[path+".biases"]
			l.gs, l.bits = c.Quant(path)
		}
		return l
	}
	gate := func(p string, block bool) *hcGate {
		g := &hcGate{norm: norm(p + "hc_norm.weight"), down: lin(p + "input_mix_weight_down"), up: lin(p + "input_mix_weight_up")}
		if block {
			if _, ok := md.weights[p+"block_inject_weight.weight"]; ok {
				g.inject = lin(p + "block_inject_weight")
				// one matmul for both, as mlx-lm merges them, when they are quantised alike
				d, in := g.down, g.inject
				if d.scales.Valid() && in.scales.Valid() && d.gs == in.gs && d.bits == in.bits {
					cat := func(name string, a, b array) array {
						return keep(p+"vboard.down_inject."+name, mlx.Concatenate([]array{a, b}, 0))
					}
					g.down = linear{w: cat("weight", d.w, in.w), scales: cat("scales", d.scales, in.scales), biases: cat("biases", d.biases, in.biases), gs: d.gs, bits: d.bits}
					g.inject, g.merged = linear{}, true
					for _, part := range []string{"weight", "scales", "biases"} {
						for _, name := range []string{p + "input_mix_weight_down." + part, p + "block_inject_weight." + part} {
							mlx.Free(md.weights[name])
							delete(md.weights, name)
						}
					}
				}
			} else {
				g.merged = true
			}
		}
		return g
	}
	attn := func(q string) (*attention, *indexer) {
		return &attention{q: lin(q + "q_proj"), k: lin(q + "k_proj"), v: lin(q + "v_proj"), o: lin(q + "o_proj"),
				qNorm: norm(q + "q_norm.weight"), kNorm: norm(q + "k_norm.weight"), gated: true},
			&indexer{qk: lin(q + "indexer.index_qk_proj"), qNorm: norm(q + "indexer.q_layernorm.weight"), kNorm: norm(q + "indexer.k_layernorm.weight")}
	}
	moeOf := func(q string) *moe {
		m := &moe{router: lin(q + "gate"), gate: lin(q + "switch_mlp.gate_proj"), up: lin(q + "switch_mlp.up_proj"),
			down: lin(q + "switch_mlp.down_proj"), topK: c.ExpertsPerTok, experts: c.Experts, normTopK: true,
			shared:     &mlp{gate: lin(q + "shared_expert.gate_proj"), up: lin(q + "shared_expert.up_proj"), down: lin(q + "shared_expert.down_proj")},
			sharedGate: lin(q + "shared_expert_gate"), hasShared: true}
		return m
	}

	md.embed = lin(prefix + "embed_tokens")
	if c.TieEmbeddings {
		md.head = md.embed
	} else {
		md.head = lin(head)
	}
	md.keyDim = c.LinearKDim * c.LinearKHeads
	md.valueDim = c.LinearVDim * c.LinearVHeads
	md.convDim = 2*md.keyDim + md.valueDim
	md.ropeDims = int(float32(c.HeadDim) * c.PartialRotary)
	md.attnScale = float32(1 / math.Sqrt(float64(c.HeadDim)))
	for i := 0; i < c.Layers; i++ {
		p := prefix + "layers." + strconv.Itoa(i) + "."
		l := layer{attnHC: gate(p+"attn_hyper_connection.", true), mlpHC: gate(p+"mlp_hyper_connection.", true), moe: moeOf(p + "mlp.")}
		if c.IsLinear(i) {
			q := p + "linear_attn."
			l.delta = &deltaNet{qkv: lin(q + "in_proj_qkv"), z: lin(q + "in_proj_z"), b: lin(q + "in_proj_b"), a: lin(q + "in_proj_a"),
				out: lin(q + "out_proj"), conv: get(q + "conv1d.weight"), aLog: get(q + "A_log"), dtBias: get(q + "dt_bias"), norm: get(q + "norm.weight")}
		} else {
			l.attn, l.idx = attn(p + "self_attn.")
		}
		if k, ok := c.IsPLE(i); ok {
			q := p + "ple."
			pl := &pleLayer{hash: newNGramHash(c, k), key: lin(q + "key_proj"), value: lin(q + "value_proj"),
				normKey: norm(q + "norm_key.weight"), normQuery: norm(q + "norm_query.weight"), normCv: norm(q + "norm_conv.weight"),
				conv: get(q + "conv1d.weight"), dil: c.NGramSize, stateLen: (c.PLEConvK - 1) * c.NGramSize}
			l.ple = pl
		}
		md.layers = append(md.layers, l)
	}
	md.mixer = gate(prefix+"hyper_connection_mixer.", false)
	if len(missing) > 0 {
		if len(missing) > 5 {
			missing = append(missing[:5], "…")
		}
		return fmt.Errorf("the checkpoint lacks %s", strings.Join(missing, ", "))
	}
	// the n-gram tables (after the check above: their pieces are freed as they are copied)
	for i := range md.layers {
		if pl := md.layers[i].ple; pl != nil {
			if err := md.wireNGram(prefix+"layers."+strconv.Itoa(i)+".ple.ple_embedding.", pl, keep); err != nil {
				return err
			}
		}
	}
	// the MTP head, when the checkpoint has it (and it is wanted: loadModel keeps "mtp." only then)
	if _, ok := md.weights["mtp.fc_embedding.weight"]; ok && c.MTPLayers > 0 {
		missing = missing[:0]
		h := &mtpHead{fcEmb: lin("mtp.fc_embedding"), fcHidden: lin("mtp.fc_hidden"), normEmb: norm("mtp.pre_fc_norm_embedding.weight"),
			normHidden: norm("mtp.pre_fc_norm_hidden.weight"), mixer: gate("mtp.hyper_connection_mixer.", false)}
		h.layer = layer{attnHC: gate("mtp.layers.0.attn_hyper_connection.", true), mlpHC: gate("mtp.layers.0.mlp_hyper_connection.", true),
			moe: moeOf("mtp.layers.0.mlp.")}
		h.layer.attn, h.layer.idx = attn("mtp.layers.0.self_attn.")
		if len(missing) > 0 {
			return fmt.Errorf("the checkpoint's MTP head lacks %s", strings.Join(missing[:min(5, len(missing))], ", "))
		}
		md.mtp = h
	}
	if fused == nil {
		fused = newFused()
	}
	dt := md.embed.scales.Dtype()
	if !md.embed.scales.Valid() {
		dt = md.embed.w.Dtype()
	}
	ones := make([]float32, c.Hidden)
	for i := range ones {
		ones[i] = 1
	}
	md.ones = keep("vboard.ones", mlx.AsType(mlx.FromFloat32(ones, len(ones)), dt))
	inv := 1 / math.Sqrt(float64(c.LinearKDim))
	qs, ks := make([]float32, c.LinearKDim), make([]float32, c.LinearKDim)
	for i := range qs {
		qs[i], ks[i] = float32(inv*inv), float32(inv)
	}
	md.qScale = keep("vboard.q_scale", mlx.AsType(mlx.FromFloat32(qs, len(qs)), dt))
	md.kScale = keep("vboard.k_scale", mlx.AsType(mlx.FromFloat32(ks, len(ks)), dt))
	for i := range md.layers {
		if d := md.layers[i].delta; d != nil {
			d.negA = keep(fmt.Sprintf("vboard.layers.%d.neg_a", i), mlx.Negative(mlx.Exp(mlx.AsType(d.aLog, mlx.Float32))))
		}
	}
	md.gdKernel = mlx.NewKernel("gated_delta_step", []string{"q", "k", "v", "g", "beta", "state_in", "T"},
		[]string{"y", "state_out"}, gatedDeltaSource)
	md.gdTraceKernel = mlx.NewKernel("gated_delta_steps", []string{"q", "k", "v", "g", "beta", "state_in", "T"},
		[]string{"y", "state_out", "states"}, gatedDeltaTraceSource)
	return nil
}

// wireNGram builds the PLE layer's tables: one per head. mlx-vlm's layout holds them as one table cut into equal row
// shards and a scale (folded into the scales and biases here, as mlx-lm does); the hash's constants in the checkpoint
// are checked against the ones the configuration gives.
func (md *model) wireNGram(p string, pl *pleLayer, keep func(string, array) array) error {
	h := pl.hash
	for name, want := range map[string][]int64{"layer_multipliers": h.mults, "ngram_heads_vocab_sizes": h.sizes, "ngram_heads_offsets": h.offsets} {
		a, ok := md.weights[p+name]
		if !ok {
			continue
		}
		got := mlx.AsType(a, mlx.Int64).Int64s()
		if fmt.Sprint(got) != fmt.Sprint(want) {
			return fmt.Errorf("%s%s: the n-gram hash of config.json (%v) is not the checkpoint's (%v)", p, name, want, got)
		}
	}
	pl.mults = keep(p+"vboard.mults", mlx.FromInt64(h.mults, len(h.mults)))
	pl.sizes = keep(p+"vboard.sizes", mlx.FromInt64(h.sizes, len(h.sizes)))
	if _, ok := md.weights[p+"ngram_embedding.0.weight"]; ok { // mlx-lm: one table per head
		for k := range h.sizes {
			path := p + "ngram_embedding." + strconv.Itoa(k)
			t := linear{w: md.weights[path+".weight"], scales: md.weights[path+".scales"], biases: md.weights[path+".biases"]}
			t.gs, t.bits = md.cfg.Quant(path)
			pl.tables = append(pl.tables, t)
		}
		return nil
	}
	shard := func(i int, part string) (array, bool) {
		a, ok := md.weights[p+"ngram_embedding.shards."+strconv.Itoa(i)+"."+part]
		return a, ok
	}
	first, ok := shard(0, "weight")
	if !ok {
		return fmt.Errorf("the checkpoint lacks %sngram_embedding", p)
	}
	n := 0
	for {
		if _, ok := shard(n, "weight"); !ok {
			break
		}
		n++
	}
	rows := int64(first.Dim(0))
	var scale array
	if s, ok := md.weights[p+"ngram_embedding.weight_scale"]; ok {
		scale = s
	}
	gs, bits := md.cfg.Quant(p + "ngram_embedding.shards.0")
	done := 0 // shards freed
	for k := range h.sizes {
		start, end := h.offsets[k], h.offsets[k]+h.sizes[k]
		if end > rows*int64(n) {
			return fmt.Errorf("%sngram_embedding: %d rows, the hash needs %d", p, rows*int64(n), end)
		}
		var t linear
		for _, part := range []string{"weight", "scales", "biases"} {
			var pieces []array
			for i := int(start / rows); int64(i)*rows < end; i++ {
				a, _ := shard(i, part)
				lo, hi := max(start-int64(i)*rows, 0), min(end-int64(i)*rows, rows)
				pieces = append(pieces, mlx.SliceAxis(a, 0, int(lo), int(hi)))
			}
			tab := mlx.Concatenate(pieces, 0)
			if part != "weight" && scale.Valid() {
				tab = mlx.Mul(tab, scale)
			}
			tab = keep(fmt.Sprintf("%svboard.table.%d.%s", p, k, part), tab)
			switch part {
			case "weight":
				t.w = tab
			case "scales":
				t.scales = tab
			default:
				t.biases = tab
			}
		}
		t.gs, t.bits = gs, bits
		mlx.Eval(t.w, t.scales, t.biases)
		mlx.FreeTemps()
		pl.tables = append(pl.tables, t)
		// the shards before the next head's first row are copied: free them
		next := end
		if k+1 < len(h.sizes) {
			next = h.offsets[k+1]
		}
		for ; int64(done+1)*rows <= next && done < n; done++ {
			for _, part := range []string{"weight", "scales", "biases"} {
				name := p + "ngram_embedding.shards." + strconv.Itoa(done) + "." + part
				mlx.Free(md.weights[name])
				delete(md.weights, name)
			}
		}
	}
	for ; done < n; done++ { // the rows past the last table
		for _, part := range []string{"weight", "scales", "biases"} {
			name := p + "ngram_embedding.shards." + strconv.Itoa(done) + "." + part
			mlx.Free(md.weights[name])
			delete(md.weights, name)
		}
	}
	return nil
}

// ---------- forward ----------

// scalar is v in a's dtype (Python's weakly typed scalars: the result keeps a's dtype).
func scalar(v float32, a array) array { return mlx.AsType(mlx.Float(v), a.Dtype()) }

// groupNorm is an RMSNorm of each of the hc streams of x ([1, L, hc·d]), then the weight over all of them.
func (md *model) groupNorm(x, w array) array {
	L := x.Dim(1)
	hc, d := md.cfg.HCCount, md.cfg.Hidden
	n := mlx.RMSNorm(mlx.Reshape(x, 1, L, hc, d), md.ones, md.cfg.RMSEps)
	return mlx.Mul(mlx.Reshape(n, 1, L, hc*d), w)
}

// mix is the gate's input to its block ([1, L, d]) and, for a block, each stream's share of the output ([1, L, hc]):
// one compiled function per quantisation of the gate's matrices.
func (md *model) mix(g *hcGate, h array) (x, inject array) {
	lins := []linear{g.down, g.up}
	if g.inject.w.Valid() {
		lins = append(lins, g.inject)
	}
	key := fmt.Sprintf("mix %v %d", g.merged, len(lins))
	for _, l := range lins {
		key += " " + l.key()
	}
	merged := g.merged
	protos := stripped(lins)
	f := md.compiled(key, func(m *model, in []array) []array {
		ls, _ := unpack(protos, in[3:])
		gg := &hcGate{norm: in[1], down: ls[0], up: ls[1], merged: merged}
		if len(ls) > 2 {
			gg.inject = ls[2]
		}
		x, inj := m.mixWith(gg, in[0], in[2])
		if inj.Valid() {
			return []array{x, inj}
		}
		return []array{x}
	})
	out := f.Call(append([]array{h, g.norm, md.ones}, pack(lins)...)...)
	if len(out) > 1 {
		return out[0], out[1]
	}
	return out[0], array{}
}

// compiledFns are the compiled functions, by the model's sizes and key: made once per process (each is a callback
// of the MLX runtime, of which a process has a fixed number), shared by every model with the same sizes.
var (
	compiledMu  sync.Mutex
	compiledFns = map[string]*mlx.Compiled{}
)

// compiled is the compiled function of key. f gets a model that has only the configuration (f must not use the
// weights of this one: the function outlives it).
func (md *model) compiled(key string, f func(m *model, in []array) []array) *mlx.Compiled {
	c := *md.cfg
	c.QuantOverride = nil
	key = fmt.Sprintf("%d %d %d %d %d %g %s", c.Hidden, c.HCCount, c.HCLowRank, c.ExpertsPerTok, c.Experts, c.RMSEps, key)
	compiledMu.Lock()
	defer compiledMu.Unlock()
	if fn, ok := compiledFns[key]; ok {
		return fn
	}
	bare := &model{cfg: &c}
	fn := mlx.Compile(func(in []array) []array { return f(bare, in) }, false)
	compiledFns[key] = fn
	return fn
}

// key tells linear layers of different quantisation apart.
func (l linear) key() string {
	if !l.scales.Valid() {
		return "dense"
	}
	return fmt.Sprintf("%d/%d", l.gs, l.bits)
}

// pack lists the layers' arrays; unpack rebuilds them from such a list (and returns the rest).
func pack(ls []linear) []array {
	var out []array
	for _, l := range ls {
		if l.scales.Valid() {
			out = append(out, l.w, l.scales, l.biases)
		} else {
			out = append(out, l.w)
		}
	}
	return out
}

// stripped are the layers without their arrays: only whether they are quantised, and how (what unpack needs).
func stripped(ls []linear) []linear {
	out := make([]linear, len(ls))
	for i, l := range ls {
		out[i] = linear{gs: l.gs, bits: l.bits}
		if l.scales.Valid() {
			out[i].quant = true
		}
	}
	return out
}

func unpack(protos []linear, in []array) ([]linear, []array) {
	out := make([]linear, len(protos))
	for i, p := range protos {
		if p.quant {
			out[i] = linear{w: in[0], scales: in[1], biases: in[2], gs: p.gs, bits: p.bits}
			in = in[3:]
		} else {
			out[i] = linear{w: in[0]}
			in = in[1:]
		}
	}
	return out, in
}

// mixWith is mix's work (ones: the RMSNorm's weight of ones).
func (md *model) mixWith(g *hcGate, h, ones array) (x, inject array) {
	c := md.cfg
	L := h.Dim(1)
	hc, d, r := c.HCCount, c.Hidden, c.HCLowRank
	normed := mlx.Mul(mlx.Reshape(mlx.RMSNorm(mlx.Reshape(h, 1, L, hc, d), ones, c.RMSEps), 1, L, hc*d), g.norm)
	down := g.down.apply(normed)
	lo := down
	if g.merged {
		lo = mlx.SliceAxis(down, 2, 0, r)
	}
	w := mlx.SiLU(mlx.Div(lo, scalar(float32(hc), lo)))
	w = mlx.Sigmoid(g.up.apply(w))
	x = mlx.Mean(mlx.Reshape(mlx.Mul(w, normed), 1, L, hc, d), 2, false)
	var logits array
	switch {
	case g.merged:
		logits = mlx.SliceAxis(down, 2, r, r+hc)
	case g.inject.w.Valid():
		logits = g.inject.apply(normed)
	default:
		return x, array{}
	}
	inject = mlx.Mul(mlx.Sigmoid(mlx.Div(logits, scalar(float32(hc), logits))), scalar(2, logits))
	return x, inject
}

// addStreams adds x ([1, L, d]) to every stream of h, scaled by inject ([1, L, hc]).
func (md *model) addStreams(h, x, inject array) array {
	hc, d := md.cfg.HCCount, md.cfg.Hidden
	f := md.compiled("add", func(_ *model, in []array) []array {
		h, x, inject := in[0], in[1], in[2]
		L := x.Dim(1)
		return []array{mlx.Add(h, mlx.Reshape(mlx.Mul(mlx.ExpandDims(x, 2), mlx.ExpandDims(inject, -1)), 1, L, hc*d))}
	})
	return f.Call(h, x, inject)[0]
}

// embedRows are the dequantised embeddings of ids ([1, L]).
func (md *model) embedRows(ids array) array {
	e := md.embed
	if !e.scales.Valid() {
		return mlx.Take(e.w, ids, 0)
	}
	return mlx.Dequantize(mlx.Take(e.w, ids, 0), mlx.Take(e.scales, ids, 0), mlx.Take(e.biases, ids, 0), e.gs, e.bits)
}

// streams4 runs tokens (after the cache's offset) through the layers: the streams after the last layer, [1, L, hc·d].
func (md *model) streams4(ids array, c *cache) array {
	L := ids.Dim(1)
	e := md.embedRows(ids)
	h := mlx.Concatenate(slicesOf(e, md.cfg.HCCount), 2)
	if len(c.layers) == 0 {
		c.layers = make([]layerCache, len(md.layers))
	}
	next := make([]layerCache, len(md.layers))
	for i := range md.layers {
		md.traceLayer = i
		h = md.layer4(&md.layers[i], h, ids, c.layers[i], c.offset, &next[i])
	}
	c.keep(next)
	c.offset += L
	return h
}

func slicesOf(a array, n int) []array {
	out := make([]array, n)
	for i := range out {
		out[i] = a
	}
	return out
}

// layer4 is one decoder layer on the streams h.
func (md *model) layer4(l *layer, h, ids array, lc layerCache, offset int, out *layerCache) array {
	if l.ple != nil {
		h = mlx.Add(h, md.ple(l.ple, h, ids, lc, out))
	}
	x, inj := md.mix(l.attnHC, h)
	var r array
	if l.delta != nil {
		r = md.deltaNet(l.delta, x, lc, out)
	} else {
		r = md.attention4(l.attn, l.idx, x, lc, offset, out)
	}
	h = md.addStreams(h, r, inj)
	x, inj = md.mix(l.mlpHC, h)
	return md.addStreams(h, md.moe4(l.moe, x), inj)
}

// logits4 merges the streams ([1, L, hc·d]) and applies the head: [1, L, vocab] float32.
func (md *model) logits4(h array) array {
	x, _ := md.mix(md.mixer, h)
	return mlx.AsType(md.head.apply(x), mlx.Float32)
}

// forward4 is forward for Qwen4: the logits of the last position, the streams of the last position kept in the
// cache (the MTP head's input).
func (md *model) forward4(ids array, c *cache) array {
	h := md.streams4(ids, c)
	L := h.Dim(1)
	last := mlx.SliceAxis(h, 1, L-1, L)
	c.setHyper(last)
	return mlx.Reshape(md.logits4(last), 1, md.cfg.Vocab)
}

// setHyper keeps the streams of the last position.
func (c *cache) setHyper(h array) {
	k := mlx.Keep(h)
	mlx.Free(c.hyper)
	c.hyper = k
}

// appendAt writes x into the buffer along axis at offset, growing it in steps of kvStep (the KV cache's way).
func appendAt(buf, x array, axis, offset int) array {
	L := x.Dim(axis)
	need := offset + L
	if !buf.Valid() || buf.Dim(axis) < need {
		shape := x.Shape()
		shape[axis] = (need + kvStep - 1) / kvStep * kvStep
		nb := mlx.Zeros(x.Dtype(), shape...)
		if buf.Valid() && offset > 0 {
			stop := x.Shape()
			stop[axis] = offset
			nb = mlx.SliceUpdate(nb, mlx.SliceAxis(buf, axis, 0, offset), make([]int, len(shape)), stop)
		}
		buf = nb
	}
	start := make([]int, len(x.Shape()))
	start[axis] = offset
	stop := x.Shape()
	stop[axis] = need
	return mlx.SliceUpdate(buf, x, start, stop)
}

// attention4 is the attention of a Qwen4 layer: Qwen3.5's gated attention over the keys the indexer picks.
func (md *model) attention4(a *attention, idx *indexer, x array, lc layerCache, offset int, out *layerCache) array {
	c := md.cfg
	L := x.Dim(1)
	D := c.HeadDim
	qp := mlx.Reshape(a.q.apply(x), 1, L, c.Heads, 2*D)
	q := mlx.SliceAxis(qp, 3, 0, D)
	gate := mlx.Reshape(mlx.SliceAxis(qp, 3, D, 2*D), 1, L, c.Heads*D)
	k := mlx.Reshape(a.k.apply(x), 1, L, c.KVHeads, D)
	v := mlx.Reshape(a.v.apply(x), 1, L, c.KVHeads, D)
	q = mlx.Transpose(mlx.RMSNorm(q, a.qNorm, c.RMSEps), 0, 2, 1, 3)
	k = mlx.Transpose(mlx.RMSNorm(k, a.kNorm, c.RMSEps), 0, 2, 1, 3)
	v = mlx.Transpose(v, 0, 2, 1, 3)
	q = mlx.RoPE(q, md.ropeDims, false, c.RopeTheta, 1, offset)
	k = mlx.RoPE(k, md.ropeDims, false, c.RopeTheta, 1, offset)
	need := offset + L
	out.keys = appendAt(lc.keys, k, 2, offset)
	out.values = appendAt(lc.values, v, 2, offset)
	keys, values := mlx.SliceAxis(out.keys, 2, 0, need), mlx.SliceAxis(out.values, 2, 0, need)

	var o array
	if mask, ok := md.selection(idx, x, lc, offset, out); ok {
		o = mlx.SDPAMask(q, keys, values, md.attnScale, mask)
	} else {
		o = mlx.SDPA(q, keys, values, md.attnScale, L > 1)
	}
	o = mlx.Reshape(mlx.Transpose(o, 0, 2, 1, 3), 1, L, c.Heads*D)
	return a.o.apply(fused.sigmoidMul.Call(o, gate)[0])
}

// selection is the indexer (mlx-lm's QSAIndexer): it keeps every token's key and the pooled key of every complete
// block of r tokens; once the context is longer than the budget, each query attends to the top budget/r blocks of
// its past (the sum over heads of relu(q·k)) and its own partial block — as a mask over all keys [1, 1, L, keys].
// false: the context fits the budget (causal attention).
func (md *model) selection(idx *indexer, x array, lc layerCache, offset int, out *layerCache) (array, bool) {
	c := md.cfg
	L := x.Dim(1)
	H, Di, r := c.IdxHeads, c.IdxHeadDim, c.IdxRatio
	qk := idx.qk.apply(x)
	q := mlx.Reshape(mlx.SliceAxis(qk, 2, 0, H*Di), 1, L, H, Di)
	raw := mlx.SliceAxis(qk, 2, H*Di, (H+1)*Di) // [1, L, Di]
	out.idxKeys = appendAt(lc.idxKeys, raw, 1, offset)
	kv := offset + L
	// the blocks the new tokens complete: the mean of their keys, normed, rotated to the block's first position
	b0, b1 := offset/r, kv/r
	out.idxBlock = lc.idxBlock
	if b1 > b0 {
		nb := b1 - b0
		rows := mlx.AsType(mlx.SliceAxis(out.idxKeys, 1, b0*r, b1*r), mlx.Float32)
		pooled := mlx.AsType(mlx.Mean(mlx.Reshape(rows, 1, nb, r, Di), 2, false), raw.Dtype())
		bk := mlx.RMSNorm(pooled, idx.kNorm, c.RMSEps)
		bk = mlx.Reshape(mlx.RoPE(mlx.Reshape(bk, 1, 1, nb, Di), md.ropeDims, false, c.RopeTheta, float32(r), b0), 1, nb, Di)
		out.idxBlock = appendAt(lc.idxBlock, bk, 1, b0)
	}
	if kv <= c.IdxBudget {
		return array{}, false
	}
	nBlocks := kv / r
	blocks := mlx.AsType(mlx.SliceAxis(out.idxBlock, 1, 0, nBlocks), mlx.Float32) // [1, nBlocks, Di]
	qn := mlx.Transpose(mlx.RMSNorm(q, idx.qNorm, c.RMSEps), 0, 2, 1, 3)
	qn = mlx.AsType(mlx.RoPE(qn, md.ropeDims, false, c.RopeTheta, 1, offset), mlx.Float32) // [1, H, L, Di]
	scores := mlx.Matmul(qn, mlx.ExpandDims(mlx.Transpose(blocks, 0, 2, 1), 1))            // [1, H, L, nBlocks]
	scores = mlx.Div(mlx.Sum(mlx.Maximum(scores, mlx.Float(0)), 1, false), mlx.Float(float32(math.Sqrt(float64(Di)))))
	// the blocks wholly in each query's past
	complete := make([]int32, L)
	pos := make([]int32, L)
	for i := range complete {
		complete[i] = int32((offset + i + 1) / r)
		pos[i] = int32(offset + i)
	}
	nComplete := mlx.FromInt32(complete, 1, L, 1)
	cols := make([]int32, nBlocks)
	for i := range cols {
		cols[i] = int32(i)
	}
	ninf := mlx.Float(float32(math.Inf(-1)))
	if offset+1 < nBlocks*r {
		scores = mlx.Where(mlx.Less(mlx.FromInt32(cols, 1, 1, nBlocks), nComplete), scores, ninf)
	}
	k := min(c.IdxBudget/r, nBlocks)
	top := mlx.AsType(mlx.SliceAxis(mlx.Argpartition(mlx.Negative(scores), k-1, -1), 2, 0, k), mlx.Int32) // [1, L, k]
	best := mlx.TakeAlongAxis(scores, top, -1)
	ids := mlx.Concatenate([]array{top, nComplete}, 2) // the picked blocks, then the query's own
	offs := make([]int32, r)
	for i := range offs {
		offs[i] = int32(i)
	}
	tok := mlx.Reshape(mlx.Add(mlx.Mul(mlx.ExpandDims(ids, -1), mlx.Int(r)), mlx.FromInt32(offs, r)), 1, L, (k+1)*r)
	// a block is picked unless masked (−∞); the own block always: its positions up to the query
	own := mlx.AsType(mlx.Add(mlx.Zeros(mlx.Int32, 1, L, 1), mlx.Int(1)), mlx.Bool)
	picked := mlx.Concatenate([]array{mlx.Less(ninf, best), own}, 2)
	valid := mlx.LogicalAnd(mlx.Repeat(picked, r, 2), mlx.LessEqual(tok, mlx.FromInt32(pos, 1, L, 1)))
	tok = mlx.Where(valid, tok, mlx.Int(kv)) // the rest into a column that is dropped
	keep := mlx.PutAlongAxis(mlx.AsType(mlx.Zeros(mlx.Int32, 1, L, kv+1), mlx.Bool), tok, mlx.AsType(mlx.Int(1), mlx.Bool), -1)
	return mlx.Reshape(mlx.SliceAxis(keep, 2, 0, kv), 1, 1, L, kv), true
}

// moe4 is Qwen4's Mixture of Experts: the router in float32, the softmax over the top-k logits, plus the gated
// shared expert.
func (md *model) moe4(m *moe, x array) array {
	lins := []linear{m.router, m.gate, m.up, m.down, m.shared.gate, m.shared.up, m.shared.down, m.sharedGate}
	key := "moe"
	for _, l := range lins {
		key += " " + l.key()
	}
	protos, topK, experts := stripped(lins), m.topK, m.experts
	f := md.compiled(key, func(bare *model, in []array) []array {
		ls, _ := unpack(protos, in[1:])
		mm := &moe{router: ls[0], gate: ls[1], up: ls[2], down: ls[3], shared: &mlp{gate: ls[4], up: ls[5], down: ls[6]}, sharedGate: ls[7],
			topK: topK, experts: experts}
		return []array{bare.moe4With(mm, in[0])}
	})
	return f.Call(append([]array{x}, pack(lins)...)...)[0]
}

func (md *model) moe4With(m *moe, x array) array {
	L := x.Dim(1)
	D := x.Dim(2)
	var logits array
	if m.router.scales.Valid() {
		logits = m.router.apply(mlx.AsType(x, mlx.Float32))
	} else {
		logits = mlx.Matmul(mlx.AsType(x, mlx.Float32), mlx.Transpose(mlx.AsType(m.router.w, mlx.Float32), 1, 0))
	}
	inds := mlx.SliceAxis(mlx.Argpartition(mlx.Negative(logits), m.topK-1, -1), 2, 0, m.topK) // [1, L, k]
	w := mlx.Softmax(mlx.TakeAlongAxis(logits, inds, -1), -1, true)
	y := md.switchGLU(m, x, inds, L, D)
	y = mlx.AsType(mlx.Sum(mlx.Mul(y, mlx.ExpandDims(w, -1)), -2, false), x.Dtype())
	sh := mlx.Mul(mlx.Sigmoid(m.sharedGate.apply(x)), m.shared.apply(x))
	return mlx.Add(y, sh)
}

// ple is the per-layer embedding (mlx-lm's PLELayer): the tokens' n-gram rows (hashed on the GPU, with the last
// n−1 tokens of the cache), gated by the streams, plus a short dilated convolution.
func (md *model) ple(p *pleLayer, h, ids array, lc layerCache, out *layerCache) array {
	c := md.cfg
	L := ids.Dim(1)
	hc, d := c.HCCount, c.Hidden
	n, per := p.hash.n, p.hash.perNGram
	prev := lc.pleHist
	if !prev.Valid() {
		e := make([]int32, n-1)
		for i := range e {
			e[i] = int32(p.hash.eos)
		}
		prev = mlx.FromInt32(e, 1, n-1)
	}
	hist := mlx.Concatenate([]array{prev, mlx.AsType(ids, mlx.Int32)}, 1)
	out.pleHist = mlx.Contiguous(mlx.SliceAxis(hist, 1, L, L+n-1))
	tr := md.tracing()
	if tr != nil {
		tr.pleHist = hist
	}
	h64 := mlx.AsType(hist, mlx.Int64)
	eos := mlx.AsType(mlx.Int(p.hash.eos), mlx.Int64)
	toks := []array{mlx.SliceAxis(h64, 1, n-1, n-1+L), mlx.SliceAxis(h64, 1, n-2, n-2+L)}
	for s := 2; s < n; s++ {
		older := mlx.SliceAxis(h64, 1, n-1-s, n-1-s+L)
		toks = append(toks, mlx.Where(mlx.Equal(toks[s-1], eos), eos, older))
	}
	mixed := mlx.Mul(toks[0], mlx.SliceAxis(p.mults, 0, 0, 1))
	var rows []array
	for s := 1; s < n; s++ {
		mixed = mlx.BitwiseXor(mixed, mlx.Mul(toks[s], mlx.SliceAxis(p.mults, 0, s, s+1)))
		lo := (s - 1) * per
		rows = append(rows, mlx.Remainder(mlx.ExpandDims(mixed, -1), mlx.SliceAxis(p.sizes, 0, lo, lo+per)))
	}
	all := mlx.AsType(mlx.Concatenate(rows, -1), mlx.Int32) // [1, L, heads]
	embs := make([]array, len(p.tables))
	for k, t := range p.tables {
		r := mlx.Reshape(mlx.SliceAxis(all, 2, k, k+1), L)
		embs[k] = mlx.Dequantize(mlx.Take(t.w, r, 0), mlx.Take(t.scales, r, 0), mlx.Take(t.biases, r, 0), t.gs, t.bits)
	}
	emb := mlx.Reshape(mlx.Concatenate(embs, -1), 1, L, c.PLEDim)

	key := mlx.Reshape(md.groupNorm(p.key.apply(emb), p.normKey), 1, L, hc, d)
	value := p.value.apply(emb)
	query := mlx.Reshape(md.groupNorm(h, p.normQuery), 1, L, hc, d)
	g := mlx.Sum(mlx.Mul(key, query), -1, true)
	g = mlx.Div(g, scalar(float32(math.Sqrt(float64(d))), g))
	g = mlx.Mul(mlx.Sqrt(mlx.Maximum(mlx.Abs(g), scalar(1e-6, g))), mlx.Sign(g))
	gated := mlx.Reshape(mlx.Mul(mlx.Sigmoid(g), mlx.ExpandDims(value, 2)), 1, L, hc*d)

	xc := md.groupNorm(gated, p.normCv)
	st := lc.pleConv
	if !st.Valid() {
		st = mlx.Zeros(xc.Dtype(), 1, p.stateLen, hc*d)
	}
	full := mlx.Concatenate([]array{st, xc}, 1)
	out.pleConv = mlx.Contiguous(mlx.SliceAxis(full, 1, L, L+p.stateLen))
	if tr != nil {
		tr.pleFull = full
	}
	conv := fused.silu.Call(mlx.Conv1d(full, p.conv, 1, 0, p.dil, hc*d))[0]
	return mlx.Add(gated, conv)
}

// mtpStreams runs the MTP head on L positions: ids are the tokens after them ([1, L]), h the model's streams at
// them ([1, L, hc·d]); c is the head's own cache. The head's streams, [1, L, hc·d].
func (md *model) mtpStreams(ids, h array, c *cache) array {
	m := md.mtp
	cf := md.cfg
	L := ids.Dim(1)
	hc, d := cf.HCCount, cf.Hidden
	e := m.fcEmb.apply(mlx.RMSNorm(md.embedRows(ids), m.normEmb, cf.RMSEps)) // [1, L, d]
	hv := m.fcHidden.apply(mlx.Reshape(mlx.RMSNorm(h, m.normHidden, cf.RMSEps), 1, L, hc, d))
	x := mlx.Reshape(mlx.Add(mlx.ExpandDims(e, 2), hv), 1, L, hc*d)
	if len(c.layers) == 0 {
		c.layers = make([]layerCache, 1)
	}
	next := make([]layerCache, 1)
	x = md.layer4(&m.layer, x, ids, c.layers[0], c.offset, &next[0])
	c.keep(next)
	c.offset += L
	return x
}

// mtpLogits merges the head's streams with its own mixer and applies the model's head: [1, L, vocab] float32.
func (md *model) mtpLogits(h array) array {
	x, _ := md.mix(md.mtp.mixer, h)
	return mlx.AsType(md.head.apply(x), mlx.Float32)
}
