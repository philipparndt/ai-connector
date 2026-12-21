//go:build darwin && arm64

package llm

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"time"
	"unicode/utf8"

	"github.com/philipparndt/ai-connector/internal/mlx"
	"github.com/philipparndt/ai-connector/internal/tokenizer"
)

// Engine runs one loaded chat model. All MLX work happens on one goroutine locked to its OS thread (MLX's streams
// and this package's temporaries are per thread); Generate calls are served one after the other.
type Engine struct {
	Cfg    *Config
	Format string // tool-call format: "json" or "xml"
	tok    *tokenizer.Tokenizer
	md     *model
	eos    map[int]bool
	work   chan func()
	wired  int // the GPU's recommended working set: kept resident while answering (like mlx-lm)
	// the sampling settings of config.json's model type and generation_config.json
	defaults Defaults

	// the shared prompt cache: the state after the last prompt of a non-private chat (a follow-up round of the same
	// conversation extends it)
	prompt []int
	snap   *cache
	// the private sessions' prompt caches (promptcache.go): each session's own, in memory only
	sessions promptCaches[*cache]
}

// Stats describe one generation.
type Stats struct {
	PromptTokens, CachedTokens, Tokens int
	Prefill, FirstToken, Total         time.Duration
	// Drafted and Accepted count the multi-token-prediction head's drafts (Qwen4)
	Drafted, Accepted int
}

// TokensPerSecond is the decoding speed (after the first token).
func (s Stats) TokensPerSecond() float64 {
	d := (s.Total - s.FirstToken).Seconds()
	if s.Tokens <= 1 || d <= 0 {
		return 0
	}
	return float64(s.Tokens-1) / d
}

// PrefillPerSecond is the prompt speed (tokens not taken from the cache).
func (s Stats) PrefillPerSecond() float64 {
	if s.Prefill <= 0 {
		return 0
	}
	return float64(s.PromptTokens-s.CachedTokens) / s.Prefill.Seconds()
}

// Available: this build can run the built-in chat model (MLX loads).
func Available() error {
	_, err := mlx.Open()
	return err
}

// Load opens MLX (unpacking it on first use) and loads the model in dir.
func Load(dir string) (*Engine, error) {
	if _, err := mlx.Open(); err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg, err := ParseConfig(raw)
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	gen, err := ReadGenerationConfig(dir)
	if err != nil {
		return nil, fmt.Errorf("generation_config.json: %w", err)
	}
	e := &Engine{Cfg: cfg, Format: cfg.ToolFormat(), tok: tok, eos: map[int]bool{}, work: make(chan func()),
		defaults: ModelDefaults(cfg, gen)}
	for _, id := range cfg.EOS {
		e.eos[id] = true
	}
	for _, s := range []string{"<|im_end|>", "<|endoftext|>"} {
		if id, ok := tok.ID(s); ok {
			e.eos[id] = true
		}
	}
	go e.loop()
	err = e.do(func() error {
		md, err := loadModel(dir, cfg)
		if err != nil {
			return err
		}
		e.md = md
		// weights are small next to the machine's memory by choice (Chat.Fits); keep freed buffers bounded
		mlx.SetCacheLimit(1 << 30)
		md.materialize()
		mlx.Seed(uint64(time.Now().UnixNano()))
		e.wired = mlx.MaxWorkingSet()
		return nil
	})
	if err != nil {
		e.Close()
		return nil, err
	}
	return e, nil
}

func (e *Engine) loop() {
	runtime.LockOSThread()
	for f := range e.work {
		f()
	}
}

// do runs f on the engine's thread (MLX errors come back as errors).
func (e *Engine) do(f func() error) error {
	done := make(chan error, 1)
	e.work <- func() {
		var err error
		mlx.WithAutoreleasePool(func() {
			err = mlx.Guard(f)
		})
		mlx.FreeTemps()
		done <- err
	}
	return <-done
}

// Close releases the model.
func (e *Engine) Close() {
	if e.work == nil {
		return
	}
	_ = e.do(func() error {
		if e.snap != nil {
			e.snap.free()
			e.snap = nil
		}
		for _, c := range e.sessions.dropAll() {
			c.free()
		}
		if e.md != nil {
			e.md.free()
			e.md = nil
		}
		mlx.ClearCache()
		return nil
	})
	close(e.work)
	e.work = nil
}

// Forget drops every prompt cache (the shared one and the private sessions') and the tokenizer's remembered words.
func (e *Engine) Forget() {
	e.tok.Forget()
	if e.work == nil {
		return
	}
	_ = e.do(func() error {
		if e.snap != nil {
			e.snap.free()
			e.snap = nil
		}
		clear(e.prompt)
		e.prompt = nil
		for _, c := range e.sessions.dropAll() {
			c.free()
		}
		return nil
	})
}

// ForgetWords drops the tokenizer's remembered words (after a private chat: its words do not stay here).
func (e *Engine) ForgetWords() { e.tok.Forget() }

// HasCache: the private session's cache key (SessionCache) has a cache now — the next round of its conversation
// continues it. Not on the engine's thread: it may be asked while another generation runs.
func (e *Engine) HasCache(key string) bool { return e.sessions.has(key) }

// ForgetCache drops a private session's cache (its session ended or went idle). It waits for a generation that
// runs.
func (e *Engine) ForgetCache(key string) {
	if e.work == nil {
		return
	}
	_ = e.do(func() error {
		if c, ok := e.sessions.drop(key); ok {
			c.free()
		}
		return nil
	})
}

// SessionCaches is how many private sessions' caches are kept now.
func (e *Engine) SessionCaches() int { return e.sessions.len() }

// cacheFor is the cache a generation starts from (cache key o.Cache) and the prompt it is after (nil, nil: none).
func (e *Engine) cacheFor(key string) (*cache, []int) {
	switch key {
	case CacheShared:
		return e.snap, e.prompt
	case CacheNone:
		return nil, nil
	}
	prompt, c, ok := e.sessions.get(key)
	if !ok {
		return nil, nil
	}
	return c, prompt
}

// keepCache keeps the state after the prompt ids as the cache of key (on the engine's thread): the shared one, a
// private session's (others dropped beyond MaxSessionCaches, and while MLX holds more than nine tenths of the
// memory the GPU should keep resident: memory pressure), or none.
func (e *Engine) keepCache(key string, c *cache, ids []int) {
	switch key {
	case CacheNone:
		return
	case CacheShared:
		if e.snap != nil {
			e.snap.free()
		}
		e.snap, e.prompt = c.snapshot(), ids
		return
	}
	for _, old := range e.sessions.put(key, slices.Clone(ids), c.snapshot(), MaxSessionCaches) {
		old.free()
	}
	for e.wired > 0 && mlx.ActiveMemory() > e.wired/10*9 {
		old, ok := e.sessions.dropOldest(key)
		if !ok {
			break
		}
		old.free()
	}
}

// Memory is MLX's active memory and its peak (bytes).
func (e *Engine) Memory() (active, peak int) {
	_ = e.do(func() error { active, peak = mlx.ActiveMemory(), mlx.PeakMemory(); return nil })
	return
}

// Defaults are the model's sampling settings with thinking on and off (ModelDefaults).
func (e *Engine) Defaults() Defaults { return e.defaults }

// ErrPromptTooLong: the conversation does not fit.
var ErrPromptTooLong = errors.New("the conversation is too long for the local model")

var (
	prof                                     = os.Getenv("MLXLAB_LLM_PROF") != ""
	profBuild, profWait, profFree, profGraph time.Duration
)

// ProfReport is the time the decoding loop spent building graphs, waiting for the GPU and releasing arrays
// (MLXLAB_LLM_PROF=1).
func ProfReport() string {
	return fmt.Sprintf("graph %v, graph+async_eval %v, wait %v, free %v", profGraph, profBuild, profWait, profFree)
}

const (
	maxPrompt    = MaxPromptTokens
	prefillChunk = 512
)

// Generate continues prompt (the rendered conversation) and passes the text on as it comes (whole UTF-8 characters).
func (e *Engine) Generate(ctx context.Context, prompt string, o Options, onText func(string)) (Stats, error) {
	var st Stats
	start := time.Now()
	ids := e.tok.Encode(prompt)
	st.PromptTokens = len(ids)
	if len(ids) == 0 {
		return st, errors.New("empty prompt")
	}
	if len(ids) > maxPrompt {
		return st, fmt.Errorf("%w (%d tokens)", ErrPromptTooLong, len(ids))
	}
	if o.MaxTokens <= 0 {
		o.MaxTokens = 4096
	}
	if o.TopK <= 0 {
		o.TopK = 20
	}
	var pending []byte
	emit := func(b []byte) {
		pending = append(pending, b...)
		n := validPrefix(pending)
		if n > 0 {
			onText(string(pending[:n]))
			pending = append(pending[:0], pending[n:]...)
		}
	}
	err := e.do(func() error {
		if e.wired > 0 {
			old := mlx.SetWiredLimit(e.wired)
			defer mlx.SetWiredLimit(old)
		}
		if e.md.mtp != nil {
			return e.generateSpec(ctx, ids, o, &st, start, func(tok int) { emit(e.tok.DecodeBytes([]int{tok}, false)) })
		}
		c, rest := e.startFrom(o.Cache, ids)
		st.CachedTokens = len(ids) - len(rest)
		defer c.free()
		// the prompt, in chunks (bounded memory); the state after it is kept for the next round
		var logits array
		for len(rest) > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
			n := min(prefillChunk, len(rest))
			logits = e.md.forward(idsArray(rest[:n]), c)
			rest = rest[n:]
			if len(rest) > 0 {
				mlx.Eval(c.arrays()...)
				mlx.FreeTemps()
			}
		}
		s := newSampler(o)
		defer s.free()
		y := mlx.Keep(s.next(logits))
		mlx.Eval(append(append(c.arrays(), y), s.state()...)...)
		st.Prefill = time.Since(start)
		e.keepCache(o.Cache, c, ids)
		mlx.FreeTemps()
		defer func() { mlx.Free(y) }()
		for i := 0; ; i++ {
			// the next step is queued before this token is read: the GPU works while Go decodes and sends
			var next array
			t0 := time.Now()
			if i+1 < o.MaxTokens {
				next = mlx.Keep(s.next(e.md.forward(mlx.Reshape(y, 1, 1), c)))
				if prof {
					profGraph += time.Since(t0)
				}
				mlx.AsyncEval(append([]array{next}, s.state()...)...)
			}
			t1 := time.Now()
			tok := y.ItemInt()
			t2 := time.Now()
			mlx.Free(y)
			y = next
			mlx.FreeTemps()
			if prof {
				profBuild += t1.Sub(t0)
				profWait += t2.Sub(t1)
				profFree += time.Since(t2)
			}
			if i == 0 {
				st.FirstToken = time.Since(start)
			}
			if e.eos[tok] {
				break
			}
			st.Tokens++
			emit(e.tok.DecodeBytes([]int{tok}, false))
			if !next.Valid() || ctx.Err() != nil {
				break
			}
		}
		return ctx.Err()
	})
	if len(pending) > 0 {
		onText(string(pending))
	}
	st.Total = time.Since(start)
	return st, err
}

// startFrom picks up the cached state when the prompt continues the last one (a new round of the same
// conversation): the cache and the tokens still to run. A model with only attention layers can also cut the cache
// back to a shorter common prefix; the recurrent state of the gated delta-net layers cannot be cut.
func (e *Engine) startFrom(key string, ids []int) (*cache, []int) {
	if snap, prompt := e.cacheFor(key); snap != nil {
		common := 0
		for common < len(ids) && common < len(prompt) && ids[common] == prompt[common] {
			common++
		}
		switch {
		case common == len(prompt) && common < len(ids):
			return snap.snapshot(), ids[common:]
		case !e.Cfg.Hybrid() && common > 0 && common < len(ids):
			c := snap.snapshot()
			c.offset = common
			return c, ids[common:]
		}
	}
	return &cache{}, ids
}

func (c *cache) arrays() []array {
	var out []array
	for i := range c.layers {
		for _, a := range c.layers[i].fields() {
			if a.Valid() {
				out = append(out, *a)
			}
		}
	}
	if c.hyper.Valid() {
		out = append(out, c.hyper)
	}
	if c.mtp != nil {
		out = append(out, c.mtp.arrays()...)
	}
	return out
}

func idsArray(ids []int) array {
	v := make([]int32, len(ids))
	for i, t := range ids {
		v[i] = int32(t)
	}
	return mlx.FromInt32(v, 1, len(ids))
}

// validPrefix is the length of b's longest prefix of whole UTF-8 characters (an incomplete character at the end
// waits for the next token).
func validPrefix(b []byte) int {
	n := len(b)
	for i := 1; i <= utf8.UTFMax-1 && i <= n; i++ {
		c := b[n-i]
		if c < 0x80 { // ASCII: complete
			return n
		}
		if c >= 0xC0 { // the leading byte of the last character: is it complete?
			need := 2
			switch {
			case c >= 0xF0:
				need = 4
			case c >= 0xE0:
				need = 3
			}
			if i < need {
				return n - i
			}
			return n
		}
	}
	return n
}
