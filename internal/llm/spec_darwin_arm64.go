//go:build darwin && arm64

package llm

// Speculative decoding with Qwen4's multi-token-prediction head. Each round the head drafts k tokens (greedily, one
// after the other: each from its own streams), the model runs the last token and the drafts in one step, and a token
// is sampled at every position. A draft counts when the model sampled that very token: the answer is the model's
// own sample at every position — the same distribution as without drafts — and every accepted draft saves a step.
//
// A rejected draft leaves the model's state one step too far. The attention's keys only need their position count
// set back (the rows are written again); the recurrent state of the gated delta-net and PLE layers is restored and
// the accepted tokens run again.
//
// The head reads the model's streams at position t and the token at t+1. It keeps its own KV cache, one position
// behind the model's: the pair for the model's last position waits for the token after it (pending).

import (
	"context"
	"os"
	"strconv"
	"time"

	"github.com/philipparndt/ai-connector/internal/mlx"
)

// mtpDraft is the number of tokens the head drafts per step (MLXLAB_LLM_MTP_DRAFT, 1–4; default 1).
var mtpDraft = func() int {
	if n, err := strconv.Atoi(os.Getenv("MLXLAB_LLM_MTP_DRAFT")); err == nil && n >= 1 && n <= 4 {
		return n
	}
	return 1
}()

// stopAfter sets the cache back to the state after the step's token at index m (of a draft check from position
// p): the attention's keys by their count (the rows past it are written again), the recurrent state of the gated
// delta-net and PLE layers from what the step recorded for each of its tokens.
func (c *cache) stopAfter(md *model, trace []layerTrace, p, m int) {
	cf := md.cfg
	set := func(dst *array, a array) {
		k := mlx.Keep(mlx.Contiguous(a))
		mlx.Free(*dst)
		*dst = k
	}
	for i, t := range trace {
		l := &c.layers[i]
		if t.states.Valid() {
			K := cf.ConvKernel
			set(&l.conv, mlx.SliceAxis(t.convIn, 1, m+1, m+K))
			set(&l.state, mlx.Reshape(mlx.SliceAxis(t.states, 0, m, m+1), 1, cf.LinearVHeads, cf.LinearVDim, cf.LinearKDim))
		}
		if t.pleFull.Valid() {
			pl := md.layers[i].ple
			set(&l.pleConv, mlx.SliceAxis(t.pleFull, 1, m+1, m+1+pl.stateLen))
			set(&l.pleHist, mlx.SliceAxis(t.pleHist, 1, m+1, m+pl.hash.n))
		}
	}
	c.offset = p + m + 1
}

// prefillMTP runs the prompt's tokens (after the cache's offset) through the model in chunks and the head over the
// pairs it can make (each token with the streams before it): the logits of the last position, [1, vocab].
func (md *model) prefillMTP(ctx context.Context, rest []int, c *cache) (array, error) {
	if c.mtp == nil {
		c.mtp = &cache{}
	}
	var logits array
	for len(rest) > 0 {
		if err := ctx.Err(); err != nil {
			return logits, err
		}
		n := min(prefillChunk, len(rest))
		chunk := rest[:n]
		h := md.streams4(idsArray(chunk), c)
		hs, toks := mlx.SliceAxis(h, 1, 0, n-1), chunk
		if c.hyper.Valid() {
			hs = mlx.Concatenate([]array{c.hyper, hs}, 1)
		} else {
			toks = chunk[1:] // the first token of the conversation has no streams before it
		}
		if len(toks) > 0 {
			md.mtpStreams(idsArray(toks), hs, c.mtp)
		}
		last := mlx.SliceAxis(h, 1, n-1, n)
		c.setHyper(last)
		rest = rest[n:]
		if len(rest) > 0 {
			mlx.Eval(c.arrays()...)
			mlx.FreeTemps()
		} else {
			logits = mlx.Reshape(md.logits4(last), 1, md.cfg.Vocab)
		}
	}
	return logits, nil
}

// generateSpec is Generate's work with drafts (on the engine's thread): it returns the stats' prompt part through
// st and passes each token on.
func (e *Engine) generateSpec(ctx context.Context, ids []int, o Options, st *Stats, start time.Time, onToken func(int)) error {
	md := e.md
	c, rest := e.startFrom(ids)
	st.CachedTokens = len(ids) - len(rest)
	defer c.free()
	logits, err := md.prefillMTP(ctx, rest, c)
	if err != nil {
		return err
	}
	s := newSampler(o)
	defer s.free()
	y := mlx.Keep(s.next(logits))
	mlx.Eval(append(append(c.arrays(), y), s.state()...)...)
	st.Prefill = time.Since(start)
	if e.snap != nil {
		e.snap.free()
	}
	e.snap, e.prompt = c.snapshot(), ids
	tok := y.ItemInt()
	mlx.Free(y)
	mlx.FreeTemps()

	k := mtpDraft
	pendIDs := []int{tok} // the head's next pairs: these tokens with the streams before them
	pendH := mlx.Keep(c.hyper)
	defer func() { mlx.Free(pendH) }()
	for first := true; ; first = false {
		// the token sampled last is the answer's
		if first {
			st.FirstToken = time.Since(start)
		}
		if e.eos[tok] {
			return nil
		}
		st.Tokens++
		onToken(tok)
		if st.Tokens >= o.MaxTokens || ctx.Err() != nil {
			return ctx.Err()
		}

		// drafts: the head over its pending pairs, then on its own streams
		mtpFrom := c.mtp.offset
		mh := md.mtpStreams(idsArray(pendIDs), pendH, c.mtp)
		mh = mlx.SliceAxis(mh, 1, mh.Dim(1)-1, mh.Dim(1))
		var drafts []array
		for j := 0; j < k; j++ {
			d := mlx.AsType(mlx.Argmax(mlx.Reshape(md.mtpLogits(mh), 1, md.cfg.Vocab), -1, false), mlx.Int32) // [1]
			drafts = append(drafts, d)
			if j+1 < k {
				mh = md.mtpStreams(mlx.Reshape(d, 1, 1), mh, c.mtp)
			}
		}
		// the check: tok and the drafts in one step, a sample at every position
		p := c.offset // tok's position
		in := mlx.Concatenate(append([]array{mlx.FromInt32([]int32{int32(tok)}, 1)}, drafts...), 0)
		md.trace = make([]layerTrace, len(md.layers))
		h := md.streams4(mlx.Reshape(in, 1, k+1), c)
		trace := md.trace
		md.trace = nil
		all := md.logits4(h) // [1, k+1, V]
		seen0 := s.seen
		if seen0.Valid() {
			seen0 = mlx.Keep(seen0)
		}
		samples := make([]array, k+1)
		seens := make([]array, k+1) // the sampler's mask after each sample
		for j := range samples {
			samples[j] = s.next(mlx.Reshape(mlx.SliceAxis(all, 1, j, j+1), 1, md.cfg.Vocab))
			if s.seen.Valid() {
				seens[j] = mlx.Keep(s.seen)
			}
		}
		out := append(append(append([]array{}, samples...), drafts...), h)
		for _, t := range trace {
			for _, a := range []array{t.convIn, t.states, t.pleFull, t.pleHist} {
				if a.Valid() {
					out = append(out, a)
				}
			}
		}
		mlx.Eval(append(append(out, c.arrays()...), s.state()...)...)
		got := make([]int, k+1)
		for j := range samples {
			got[j] = samples[j].ItemInt()
		}
		m := 0 // drafts accepted
		for m < k && got[m] == drafts[m].ItemInt() {
			m++
		}
		st.Drafted += k
		st.Accepted += m
		// the sampler's mask: up to the sample used last
		if seen0.Valid() {
			mlx.Free(s.seen)
			s.seen = mlx.Keep(seens[m])
			mlx.Free(seen0)
		}
		for _, a := range seens {
			mlx.Free(a)
		}
		accepted := make([]int, m)
		for j := range accepted {
			accepted[j] = got[j]
		}
		next := got[m]

		// the state after tok and the accepted drafts, and the head's pairs for them
		if m < k {
			c.stopAfter(md, trace, p, m)
		}
		hAcc := h
		c.setHyper(mlx.SliceAxis(hAcc, 1, m, m+1))
		c.mtp.offset = mtpFrom + len(pendIDs) // the head's drafts on its own streams are done again with the model's
		pendIDs = append(append([]int{}, accepted...), next)
		ph := mlx.Keep(mlx.SliceAxis(hAcc, 1, 0, m+1))
		mlx.Free(pendH)
		pendH = ph
		mlx.FreeTemps() // the state stays lazy: the next round's step computes it

		for _, d := range accepted {
			if e.eos[d] {
				return nil
			}
			st.Tokens++
			onToken(d)
			if st.Tokens >= o.MaxTokens || ctx.Err() != nil {
				return ctx.Err()
			}
		}
		tok = next
	}
}
