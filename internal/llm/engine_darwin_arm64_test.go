//go:build darwin && arm64

package llm

import (
	"context"

	"encoding/json"
	"github.com/philipparndt/ai-connector/internal/mlx"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
)

// Parity of the logits with mlx-lm: MLXLAB_LLM_DIR=<model folder> MLXLAB_LLM_LOGITS=<file> ({"ids": […],
// "logits": […] of the last position, "logits2": the same with the prompt run in two halves through the cache}).
func TestLogits(t *testing.T) {
	dir, ref := os.Getenv("MLXLAB_LLM_DIR"), os.Getenv("MLXLAB_LLM_LOGITS")
	if dir == "" || ref == "" {
		t.Skip("MLXLAB_LLM_DIR / MLXLAB_LLM_LOGITS not set")
	}
	raw, err := os.ReadFile(ref)
	if err != nil {
		t.Fatal(err)
	}
	var r struct {
		Prompt          string
		IDs             []int
		Logits, Logits2 []float32
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		t.Fatal(err)
	}
	e, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if ids := e.tok.Encode(r.Prompt); !slices.Equal(ids, r.IDs) {
		t.Fatalf("prompt tokens differ:\n%v\n%v", ids, r.IDs)
	}
	for _, split := range []int{len(r.IDs), len(r.IDs) / 2} {
		var got []float32
		err := e.do(func() error {
			c := &cache{}
			defer c.free()
			var l array
			for from := 0; from < len(r.IDs); from += split {
				l = e.md.forward(idsArray(r.IDs[from:min(from+split, len(r.IDs))]), c)
			}
			got = l.Float32s()
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		maxDiff, selfMax, argGot, argRef := float32(0), float32(0), 0, 0
		var sum, self float64
		for i := range got {
			maxDiff = max(maxDiff, abs32(got[i]-r.Logits[i]))
			sum += float64(abs32(got[i] - r.Logits[i]))
			if len(r.Logits2) == len(got) {
				self += float64(abs32(r.Logits2[i] - r.Logits[i]))
				selfMax = max(selfMax, abs32(r.Logits2[i]-r.Logits[i]))
			}
			if got[i] > got[argGot] {
				argGot = i
			}
			if r.Logits[i] > r.Logits[argRef] {
				argRef = i
			}
		}
		t.Logf("split %d: max |Δlogit| %.3f, mean %.4f (mlx-lm whole vs. halves: max %.3f, mean %.4f), top token %d (mlx-lm %d), top logit %.3f (mlx-lm %.3f)",
			split, maxDiff, sum/float64(len(got)), selfMax, self/float64(len(got)), argGot, argRef, got[argGot], r.Logits[argRef])
		// bf16 noise: a model whose logits move more when mlx-lm itself only splits the prompt (Qwen4: up to ~1.7) may
		// differ from it as much
		if argGot != argRef || maxDiff > max(1.0, 1.25*selfMax) {
			t.Errorf("split %d: logits differ from mlx-lm (max %.3f)", split, maxDiff)
		}
	}
}

// Speed: MLXLAB_LLM_DIR=<model folder> MLXLAB_LLM_BENCH=<prompt file> go test -run TestBench -v ./internal/llm
// (twice: the second run has the kernels compiled and the memory warm; the prompt cache is dropped in between).
func TestBench(t *testing.T) {
	dir, p := os.Getenv("MLXLAB_LLM_DIR"), os.Getenv("MLXLAB_LLM_BENCH")
	if dir == "" || p == "" {
		t.Skip("MLXLAB_LLM_DIR / MLXLAB_LLM_BENCH not set")
	}
	prompt, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	e, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	t.Logf("load %.1f s", time.Since(start).Seconds())
	for run := 0; run < 2; run++ {
		e.prompt = nil // no prompt cache
		st, err := e.Generate(context.Background(), string(prompt), Options{MaxTokens: 100}, func(string) {})
		if err != nil {
			t.Fatal(err)
		}
		_, peak := e.Memory()
		t.Logf("run %d: prompt %d tokens at %.0f tokens/s (first token %.2f s), %d tokens at %.1f tokens/s, peak %.1f GB",
			run, st.PromptTokens, st.PrefillPerSecond(), st.FirstToken.Seconds(), st.Tokens, st.TokensPerSecond(), float64(peak)/(1<<30))
		if st.Drafted > 0 {
			t.Logf("run %d: %d of %d drafts accepted (%.0f%%)", run, st.Accepted, st.Drafted, 100*float64(st.Accepted)/float64(st.Drafted))
		}
	}
	if prof {
		t.Log(ProfReport())
	}
}

func abs32(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}

// With a real model: MLXLAB_LLM_DIR=<model folder> go test -run TestGenerate -v ./internal/llm
// (e.g. ~/.lmstudio/models/mlx-community/Qwen3.6-35B-A3B-4bit). MLXLAB_LLM_REF=<file> compares the greedy answer
// with mlx-lm's ({"prompt": …, "text": …}, written by mlx_lm.generate with temperature 0).
func TestGenerate(t *testing.T) {
	dir := os.Getenv("MLXLAB_LLM_DIR")
	if dir == "" {
		t.Skip("MLXLAB_LLM_DIR not set")
	}
	start := time.Now()
	e, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	act, _ := e.Memory()
	t.Logf("loaded %s (%s) in %.1f s, %.1f GB", dir, e.Cfg.ModelType, time.Since(start).Seconds(), float64(act)/(1<<30))

	var ref struct{ Prompt, Text string }
	if p := os.Getenv("MLXLAB_LLM_REF"); p != "" {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &ref); err != nil {
			t.Fatal(err)
		}
	} else {
		ref.Prompt = Render(e.Format, []Message{{Role: "user", Content: "Name three colours of the rainbow, comma-separated."}}, nil, false)
	}
	var out strings.Builder
	st, err := e.Generate(context.Background(), ref.Prompt, Options{MaxTokens: 80}, func(s string) { out.WriteString(s) })
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%q", out.String())
	t.Logf("prompt %d tokens, first token %.2f s, %d tokens, %.1f tokens/s", st.PromptTokens, st.FirstToken.Seconds(), st.Tokens, st.TokensPerSecond())
	if prof {
		t.Log(ProfReport())
	}
	// bf16 rounding differs a little between any two implementations (mlx-lm itself answers differently with the
	// prompt in one piece or two): greedy answers agree at the start, TestLogits checks the numbers
	if n := min(24, len(ref.Text)); ref.Text != "" && !strings.HasPrefix(out.String(), ref.Text[:n]) {
		t.Errorf("differs from mlx-lm:\n got %q\nwant %q", out.String(), ref.Text)
	}

	// a follow-up round continues from the cached prompt
	prompt2 := ref.Prompt + out.String() + "<|im_end|>\n<|im_start|>user\nAnd one more?<|im_end|>\n<|im_start|>assistant\n"
	out.Reset()
	st2, err := e.Generate(context.Background(), prompt2, Options{MaxTokens: 30}, func(s string) { out.WriteString(s) })
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("round 2: %q (cached %d of %d prompt tokens, first token %.2f s)", out.String(), st2.CachedTokens, st2.PromptTokens, st2.FirstToken.Seconds())
	if st2.CachedTokens != st.PromptTokens {
		t.Errorf("round 2 reused %d tokens, want %d", st2.CachedTokens, st.PromptTokens)
	}
}

// Drafts change nothing but the speed: greedy answers with and without Qwen4's MTP head (MLXLAB_LLM_DIR=<a model
// with one>, MLXLAB_LLM_BENCH=<prompt file>). The check runs several tokens in one step, and this model's logits
// move by up to ~2 with how the tokens are batched (mlx-lm's own do, TestLogits): the answers may part where two
// tokens are that close — but only there.
func TestMTPSameAnswer(t *testing.T) {
	dir, p := os.Getenv("MLXLAB_LLM_DIR"), os.Getenv("MLXLAB_LLM_BENCH")
	if dir == "" || p == "" {
		t.Skip("MLXLAB_LLM_DIR / MLXLAB_LLM_BENCH not set")
	}
	prompt, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	e, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if e.md.mtp == nil {
		t.Skip("no MTP head")
	}
	answer := func() ([]int, Stats) {
		e.prompt = nil
		var b strings.Builder
		st, err := e.Generate(context.Background(), string(prompt), Options{MaxTokens: 200}, func(s string) { b.WriteString(s) })
		if err != nil {
			t.Fatal(err)
		}
		return e.tok.Encode(b.String()), st
	}
	with, st := answer()
	head := e.md.mtp
	e.md.mtp = nil
	without, _ := answer()
	e.md.mtp = head
	same := 0
	for same < len(with) && same < len(without) && with[same] == without[same] {
		same++
	}
	t.Logf("%d tokens with drafts, %d without, the same for %d; %d of %d drafts accepted", len(with), len(without), same, st.Accepted, st.Drafted)
	if same == len(with) || same == len(without) {
		return
	}
	// the parting: the two tokens' logits after the common prefix (in one step)
	ids := append(e.tok.Encode(string(prompt)), without[:same]...)
	_ = e.do(func() error {
		c := &cache{}
		defer c.free()
		l := e.md.forward(idsArray(ids), c).Float32s()
		a, b := l[with[same]], l[without[same]]
		t.Logf("parted after %d tokens: %q %.3f (with drafts), %q %.3f (without)", same,
			e.tok.DecodeBytes(with[same:same+1], false), a, e.tok.DecodeBytes(without[same:same+1], false), b)
		if abs32(a-b) > 2 {
			t.Errorf("not a close call: the drafts changed the answer")
		}
		return nil
	})
}

// After a rejected draft the state is the one after the accepted tokens: the logits of the next token are those of
// running the tokens one by one (up to the batching's rounding).
func TestMTPStopAfter(t *testing.T) {
	dir, p := os.Getenv("MLXLAB_LLM_DIR"), os.Getenv("MLXLAB_LLM_BENCH")
	if dir == "" || p == "" {
		t.Skip("MLXLAB_LLM_DIR / MLXLAB_LLM_BENCH not set")
	}
	prompt, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	e, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if !e.Cfg.Qwen4() {
		t.Skip("not Qwen4")
	}
	ids := e.tok.Encode(string(prompt))
	a, b, wrong := 9707, 1879, 553
	_ = e.do(func() error {
		run := func(steps func(c *cache) array) []float32 {
			c := &cache{}
			defer c.free()
			mlx.Eval(e.md.forward(idsArray(ids), c))
			return steps(c).Float32s()
		}
		oneByOne := run(func(c *cache) array {
			e.md.forward(idsArray([]int{a}), c)
			return e.md.forward(idsArray([]int{b}), c)
		})
		diff := func(l []float32) (float32, float32) {
			var maxD, sum float32
			for i := range oneByOne {
				d := abs32(oneByOne[i] - l[i])
				maxD, sum = max(maxD, d), sum+d
			}
			return maxD, sum / float32(len(l))
		}
		// the batching's own rounding: a and b in one step
		together := run(func(c *cache) array {
			return mlx.Reshape(mlx.SliceAxis(e.md.logits4(e.md.streams4(idsArray([]int{a, b}), c)), 1, 1, 2), 1, e.Cfg.Vocab)
		})
		_, noise := diff(together)
		rejectedAfter := func(in []int, m int) []float32 {
			return run(func(c *cache) array {
				p := c.offset
				e.md.trace = make([]layerTrace, len(e.md.layers))
				h := e.md.streams4(idsArray(in), c)
				trace := e.md.trace
				e.md.trace = nil
				mlx.Eval(append(c.arrays(), h)...)
				c.stopAfter(e.md, trace, p, m)
				return e.md.forward(idsArray([]int{b}), c)
			})
		}
		// the control: the state after the rejected token instead
		_, wrongState := diff(rejectedAfter([]int{a, wrong}, 1))
		t.Logf("one step for a and b: mean |Δlogit| %.4f; the state after the rejected draft: %.4f", noise, wrongState)
		for _, in := range [][]int{{a, wrong}, {a, wrong, wrong}} {
			maxD, mean := diff(rejectedAfter(in, 0))
			t.Logf("%d drafts rejected: max |Δlogit| %.3f, mean %.4f", len(in)-1, maxD, mean)
			if mean > 2*noise || mean > wrongState/2 {
				t.Errorf("%d drafts rejected: the state is not the one after the accepted token", len(in)-1)
			}
		}
		return nil
	})
}
