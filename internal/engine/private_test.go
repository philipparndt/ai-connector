package engine

import (
	"testing"

	"github.com/philipparndt/ai-connector/internal/llm"
)

// Which models take private jobs, and where they run: the built-in chat models and a runtime on this machine do;
// Claude Code, a runtime at another host, other kinds and engines not known here do not.
func TestPrivacy(t *testing.T) {
	served := func(url string) *servedModel {
		return &servedModel{Runtime: &Runtime{Name: "rt", URL: url}, Model: "m"}
	}
	for _, c := range []struct {
		name     string
		m        Model
		private  bool
		location string
	}{
		{"the built-in chat", Model{ID: "qwen", Kind: Chat, Backend: "mlx-go"}, true, LocationLocal},
		{"Ollama on this machine", Model{ID: "ollama/q", Kind: Chat, Backend: BackendOpenAI, served: served("http://127.0.0.1:11434/v1")}, true, LocationLocal},
		{"a runtime on localhost", Model{ID: "x/q", Kind: Chat, Backend: BackendOpenAI, served: served("http://localhost:8080/v1")}, true, LocationLocal},
		{"a runtime on ::1", Model{ID: "x/q", Kind: Chat, Backend: BackendOpenAI, served: served("http://[::1]:8080/v1")}, true, LocationLocal},
		{"a runtime's embedder", Model{ID: "x/e", Kind: Embed, Backend: BackendOpenAI, served: served("http://127.0.0.1:8080/v1")}, false, LocationLocal},
		{"a runtime at another host", Model{ID: "x/q", Kind: Chat, Backend: BackendOpenAI, served: served("https://api.example.com/v1")}, false, LocationCloud},
		{"a runtime in the LAN", Model{ID: "x/q", Kind: Chat, Backend: BackendOpenAI, served: served("http://192.168.1.20:8000/v1")}, false, LocationCloud},
		{"a runtime model without its runtime", Model{ID: "x/q", Kind: Chat, Backend: BackendOpenAI}, false, LocationCloud},
		{"OpenRouter", Model{ID: "openrouter/z-ai/glm-5.3:free", Kind: Chat, Backend: BackendOpenRouter, served: served(OpenRouterURL)}, false, LocationCloud},
		{"Claude Code", Model{ID: "claude-code/sonnet", Kind: Chat, Backend: BackendClaudeCode}, false, LocationCloud},
		{"Claude Code by its id", Model{ID: "claude-code/opus", Kind: Chat, Backend: "mlx-go"}, false, LocationCloud},
		{"an image model", Model{ID: "flux", Kind: Image, Backend: "mflux"}, false, LocationLocal},
		{"a chat model of another engine", Model{ID: "c", Kind: Chat, Backend: "vllm-mlx"}, false, LocationLocal},
	} {
		private, location := Privacy(&c.m)
		if private != c.private || location != c.location {
			t.Errorf("%s: private %v, location %q", c.name, private, location)
		}
	}
	ms := []*Model{{ID: "qwen", Kind: Chat, Backend: "mlx-go"}}
	shown := WithPrivacy(ms)
	if !shown[0].Private || shown[0].Location != LocationLocal || ms[0].Private || ms[0].Location != "" {
		t.Fatalf("WithPrivacy: %+v from %+v", shown[0], ms[0])
	}
}

// The prompt cache a chat reads and keeps: the shared one for a plain chat, none for a private chat without a
// session, a session's own for a round of a private session — never another's, never the shared one.
func TestCacheKey(t *testing.T) {
	const a, b = "0123456789abcdef0123456789abcdef", "fedcba9876543210fedcba9876543210"
	plain := cacheKey(Request{})
	lone := cacheKey(Request{Private: true})
	ka, kb := cacheKey(Request{Private: true, PrivateSession: a}), cacheKey(Request{Private: true, PrivateSession: b})
	if plain != llm.CacheShared || lone != llm.CacheNone || ka != llm.SessionCache(a) || ka == kb || ka == plain || ka == lone {
		t.Fatalf("cache keys: %q %q %q %q", plain, lone, ka, kb)
	}
	// a session named on a plain chat is no session (the job manager refuses it before)
	if cacheKey(Request{PrivateSession: a}) != llm.CacheShared {
		t.Fatal("a plain chat read a session's cache")
	}
	if o := chatOptions(llm.Defaults{}, Request{Private: true, PrivateSession: a}); o.Cache != ka {
		t.Fatalf("chatOptions: %q", o.Cache)
	}
	if ev := SessionStats(true); ev.Type != "stats" || ev.Data["sessionCache"] != SessionWarm || SessionStats(false).Data["sessionCache"] != SessionCold {
		t.Fatalf("SessionStats: %+v", ev)
	}
}
