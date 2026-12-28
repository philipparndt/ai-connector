package main

import (
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// The command's flags come first; the first other argument (or --) begins claude's.
func TestParseClaudeArgs(t *testing.T) {
	for _, c := range []struct {
		args []string
		want claudeOptions
	}{
		{nil, claudeOptions{}},
		{[]string{"--model", "qwen3.6", "-p", "hi"}, claudeOptions{model: "qwen3.6", args: []string{"-p", "hi"}}},
		{[]string{"--model=x", "--print-env"}, claudeOptions{model: "x", printEnv: true}},
		{[]string{"--help"}, claudeOptions{help: true}},
		{[]string{"--", "--help", "--model", "y"}, claudeOptions{args: []string{"--help", "--model", "y"}}},
		{[]string{"-c", "--model", "y"}, claudeOptions{args: []string{"-c", "--model", "y"}}},
	} {
		got, err := parseClaudeArgs(c.args)
		if err != nil || !reflect.DeepEqual(got, c.want) {
			t.Errorf("%q: %+v %v", c.args, got, err)
		}
	}
	for _, bad := range [][]string{{"--model"}, {"--model="}} {
		if _, err := parseClaudeArgs(bad); err == nil {
			t.Errorf("%q: no error", bad)
		}
	}
}

// The environment: ours set (replacing what was there, but for a context window of the person's own),
// ANTHROPIC_API_KEY gone, the rest kept.
func TestClaudeEnv(t *testing.T) {
	env := claudeEnv([]string{"PATH=/bin", "ANTHROPIC_API_KEY=sk-x", "ANTHROPIC_MODEL=old", "HOME=/h"},
		"http://127.0.0.1:5000", "aic_t", "qwen3.6-35b-a3b")
	want := []string{"PATH=/bin", "HOME=/h",
		"ANTHROPIC_AUTH_TOKEN=aic_t", "ANTHROPIC_BASE_URL=http://127.0.0.1:5000",
		"ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3.6-35b-a3b", "ANTHROPIC_DEFAULT_OPUS_MODEL=qwen3.6-35b-a3b",
		"ANTHROPIC_DEFAULT_SONNET_MODEL=qwen3.6-35b-a3b", "ANTHROPIC_MODEL=qwen3.6-35b-a3b",
		"ANTHROPIC_SMALL_FAST_MODEL=qwen3.6-35b-a3b", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1", "CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536"}
	if !slices.Equal(env, want) {
		t.Fatalf("env\n%s", strings.Join(env, "\n"))
	}
	// a window the person set stays
	env = claudeEnv([]string{"CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768"}, "http://x", "t", "m")
	if !slices.Contains(env, "CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768") || slices.Contains(env, "CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536") {
		t.Fatalf("own window\n%s", strings.Join(env, "\n"))
	}
	lines := exportLines("http://x", "it's", "m")
	if !strings.HasPrefix(lines, "unset ANTHROPIC_API_KEY\n") || !strings.Contains(lines, `export ANTHROPIC_AUTH_TOKEN='it'\''s'`+"\n") ||
		!strings.Contains(lines, "export ANTHROPIC_MODEL='m'\n") {
		t.Fatalf("export lines\n%s", lines)
	}
}

// The default chat model: the one /v1/models marks, else the first chat model that is not Claude Code or
// OpenRouter's.
func TestDefaultChatModel(t *testing.T) {
	answer := func(body string) string {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/v1/models" || r.Header.Get("Authorization") != "Bearer tok" {
				w.WriteHeader(401)
				return
			}
			w.Write([]byte(body))
		}))
		t.Cleanup(ts.Close)
		return ts.URL
	}
	for body, want := range map[string]string{
		`{"data":[{"id":"e","kind":"embed"},{"id":"a","kind":"chat"},{"id":"b","kind":"chat","default":true}]}`: "b",
		`{"data":[{"id":"claude-code/sonnet","kind":"chat"},{"id":"a","kind":"chat"}]}`:                         "a",
		`{"data":[{"id":"openrouter/z-ai/glm-5.3:free","kind":"chat"},{"id":"qwen","kind":"chat"}]}`:            "qwen",
	} {
		if got, err := defaultChatModel(answer(body), "tok"); err != nil || got != want {
			t.Errorf("%s: %q %v", body, got, err)
		}
	}
	if _, err := defaultChatModel(answer(`{"data":[{"id":"e","kind":"embed"}]}`), "tok"); err == nil || !strings.Contains(err.Error(), "no chat model") {
		t.Errorf("none: %v", err)
	}
	if got, err := defaultChatModel(answer(`{"data":[{"id":"openrouter/z-ai/glm-5.3:free","kind":"chat"}]}`), "tok"); err == nil || !strings.Contains(err.Error(), "--model") {
		t.Errorf("only OpenRouter's: %q %v", got, err)
	}
	if _, err := defaultChatModel(answer(`{}`), "wrong"); err == nil || !strings.Contains(err.Error(), "401") {
		t.Errorf("refused: %v", err)
	}
}

// Without a running ai-connector local it says how to start one.
func TestClaudeNotRunning(t *testing.T) {
	t.Setenv("MLXLAB_HOME", t.TempDir())
	err := claudeCommand([]string{"-p", "hi"})
	if err == nil || !strings.Contains(err.Error(), "ai-connector local does not run on this computer") {
		t.Fatalf("%v", err)
	}
}
