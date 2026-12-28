package engine

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/philipparndt/ai-connector/internal/llm"
)

const openRouterList = `{"data":[
 {"id":"z-ai/glm-5.3:free","name":"GLM 5.3 (free)","context_length":1048576,"architecture":{"input_modalities":["text"],"output_modalities":["text"]},"supported_parameters":["tools","reasoning"],"reasoning":{"mandatory":false}},
 {"id":"Prime/intellect:free","name":"INTELLECT (free)","architecture":{"input_modalities":["text","image"],"output_modalities":["text"]},"supported_parameters":["tools","reasoning"],"reasoning":{"mandatory":true}},
 {"id":"plain/chat:free","architecture":{"input_modalities":["text"],"output_modalities":["text"]},"supported_parameters":["tools"]},
 {"id":"openrouter/free","architecture":{"input_modalities":["text"],"output_modalities":["text"]}},
 {"id":"google/lyria:free","architecture":{"input_modalities":["text"],"output_modalities":["text","audio"]}},
 {"id":"vendor/paid","name":"Paid","architecture":{"input_modalities":["text"],"output_modalities":["text"]}}]}`

// fakeOpenRouter answers GET /models (while up) and streams a tool call; it counts the list's reads.
func fakeOpenRouter(t *testing.T, up *bool, lists *int, got *map[string]any) *OpenRouterBackend {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/v1/models", func(w http.ResponseWriter, r *http.Request) {
		*lists++
		if !*up {
			http.Error(w, "down", http.StatusBadGateway)
			return
		}
		fmt.Fprint(w, openRouterList)
	})
	mux.HandleFunc("POST /api/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer sk-or-1" {
			w.WriteHeader(http.StatusUnauthorized)
			fmt.Fprint(w, `{"error":{"message":"No cookie auth credentials found","code":401}}`)
			return
		}
		*got = nil
		json.NewDecoder(r.Body).Decode(got)
		fmt.Fprint(w, ": OPENROUTER PROCESSING\n\n"+
			`data: {"choices":[{"delta":{"content":"Let me look."}}]}`+"\n\n"+
			`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"search_books","arguments":"{}"}}]}}]}`+"\n\n"+
			"data: [DONE]\n\n")
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return &OpenRouterBackend{Catalog: &Catalog{}, Key: "sk-or-1", URL: srv.URL + "/api/v1"}
}

func catalogIDs(c *Catalog) string {
	var ids []string
	for _, m := range c.List() {
		ids = append(ids, strings.TrimPrefix(m.ID, "openrouter/"))
	}
	return strings.Join(ids, " ")
}

func TestOpenRouterModels(t *testing.T) {
	const free = "openrouter/free plain/chat:free prime/intellect:free z-ai/glm-5.3:free"
	for models, want := range map[string]string{
		"":                       free, // nothing that costs unless it is asked for
		"free":                   free,
		"all":                    "openrouter/free plain/chat:free prime/intellect:free vendor/paid z-ai/glm-5.3:free",
		"vendor/paid":            "vendor/paid",
		"free, Vendor/Paid,nope": "openrouter/free plain/chat:free prime/intellect:free vendor/paid z-ai/glm-5.3:free",
	} {
		up, lists, got := true, 0, map[string]any{}
		b := fakeOpenRouter(t, &up, &lists, &got)
		b.Models = models
		if err := b.Discover(context.Background()); err != nil {
			t.Fatal(err)
		}
		if ids := catalogIDs(b.Catalog); ids != want {
			t.Errorf("%q offers %q, want %q", models, ids, want)
		}
	}
}

func TestOpenRouterListKept(t *testing.T) {
	up, lists, got := false, 0, map[string]any{}
	b := fakeOpenRouter(t, &up, &lists, &got)
	if b.Discover(context.Background()) == nil {
		t.Error("a failed list is no error")
	}
	up = true
	for range 3 { // tried again at once after the failure, then good for a while
		if err := b.Discover(context.Background()); err != nil {
			t.Fatal(err)
		}
	}
	if lists != 2 {
		t.Errorf("the list was read %d times, want 2", lists)
	}
	up, b.listed = false, b.listed.Add(-openRouterFresh)
	if b.Discover(context.Background()) == nil || len(b.Catalog.List()) != 4 {
		t.Errorf("OpenRouter did not answer and the models went: %q", catalogIDs(b.Catalog))
	}
}

func TestOpenRouterChat(t *testing.T) {
	up, lists, got := true, 0, map[string]any{}
	b := fakeOpenRouter(t, &up, &lists, &got)
	if err := b.Discover(context.Background()); err != nil {
		t.Fatal(err)
	}
	r := Request{Messages: []llm.Message{{Role: "user", Content: "hi"}}, Tools: []llm.Tool{{Name: "search_books"}}}
	for _, c := range []struct {
		model, id string
		think     bool
		want      string // the request's "reasoning"
	}{
		{"openrouter/z-ai/glm-5.3:free", "z-ai/glm-5.3:free", false, `{"enabled":false}`},
		{"openrouter/z-ai/glm-5.3:free", "z-ai/glm-5.3:free", true, `{"enabled":true}`},
		{"openrouter/prime/intellect:free", "Prime/intellect:free", false, `null`}, // refuses to have it turned off
		{"openrouter/plain/chat:free", "plain/chat:free", true, `null`},
	} {
		m := b.Catalog.Find(c.model)
		if m == nil {
			t.Fatalf("%s is not there", c.model)
		}
		r.Think = c.think
		var text string
		var result map[string]any
		if err := b.Run(context.Background(), m, r, "", func(e Event) {
			switch e.Type {
			case "text":
				text += e.Text
			case "result":
				result = e.Data
			}
		}); err != nil {
			t.Fatal(err)
		}
		if reasoning, _ := json.Marshal(got["reasoning"]); string(reasoning) != c.want || got["model"] != c.id || got["chat_template_kwargs"] != nil {
			t.Errorf("%s think %v: sent %v", c.model, c.think, got)
		}
		calls, _ := json.Marshal(result["toolCalls"])
		if text != "Let me look." || string(calls) != `[{"arguments":"{}","id":"c1","name":"search_books"}]` {
			t.Errorf("answer %q, calls %s", text, calls)
		}
	}
	if m := b.Catalog.Find("openrouter/prime/intellect:free"); !m.Images || m.Kind != Chat || !m.Here {
		t.Errorf("model %+v", m)
	}

	b.Key = "wrong"
	b.listed = b.listed.Add(-openRouterFresh)
	b.Discover(context.Background())
	err := b.Run(context.Background(), b.Catalog.Find("openrouter/plain/chat:free"), r, "", func(Event) {})
	if err == nil || !strings.Contains(err.Error(), "401") || strings.Contains(err.Error(), "wrong") {
		t.Errorf("a wrong key: %v", err)
	}
}

func TestOpenRouterKey(t *testing.T) {
	root := t.TempDir()
	t.Setenv("MLXLAB_OPENROUTER_KEY", "")
	t.Setenv("OPENROUTER_API_KEY", "sk-of-another-program")
	if k, err := OpenRouterKey(root); k != "" || err != nil {
		t.Errorf("no key: %q %v", k, err)
	}
	if err := os.WriteFile(filepath.Join(root, "openrouter-key"), []byte("sk-file\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if k, _ := OpenRouterKey(root); k != "sk-file" {
		t.Errorf("the file's key: %q", k)
	}
	t.Setenv("MLXLAB_OPENROUTER_KEY", "sk-env")
	if k, _ := OpenRouterKey(root); k != "sk-env" {
		t.Errorf("the environment's key: %q", k)
	}
}
