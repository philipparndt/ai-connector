package engine

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
)

// BackendOpenRouter is the backend name of OpenRouter's models.
const BackendOpenRouter = "openrouter"

// OpenRouterURL is OpenRouter's API base.
const OpenRouterURL = "https://openrouter.ai/api/v1"

// openRouterKeyFile holds the API key, in the config dir.
const openRouterKeyFile = "openrouter-key"

// openRouterFresh: how long a model list is good for (it is large and changes a few times a day).
const openRouterFresh = 10 * time.Minute

// OpenRouterBackend runs chats on OpenRouter's models, with the worker's API key. Unlike the local runtimes
// (OpenAIBackend, whose protocol it speaks) this is a cloud: what is asked leaves the network. So it is there only
// with a key made for it, offers only the free models unless told otherwise, and the server never picks one of its
// models by itself. It needs nothing of this machine: its jobs run beside the queue.
type OpenRouterBackend struct {
	Catalog *Catalog
	Key     string
	Models  string       // which models: "" or "free", "all", or a comma list of ids and those words
	URL     string       // "": OpenRouterURL
	Client  *http.Client // nil: http.DefaultClient

	mu     sync.Mutex
	listed time.Time // when the list was last read
}

func (b *OpenRouterBackend) Name() string   { return BackendOpenRouter }
func (b *OpenRouterBackend) Heavy() bool    { return false }
func (b *OpenRouterBackend) Parallel() bool { return true }
func (b *OpenRouterBackend) Loaded() string { return "" }
func (b *OpenRouterBackend) Unload()        {}

// OpenRouterKey is the API key of this worker: $MLXLAB_OPENROUTER_KEY, else the file openrouter-key in the config
// dir root; "" when there is none. $OPENROUTER_API_KEY is not read: it is there for other programs, and a worker
// shares its models with everyone who may use the server.
func OpenRouterKey(root string) (string, error) {
	if k := strings.TrimSpace(os.Getenv("MLXLAB_OPENROUTER_KEY")); k != "" {
		return k, nil
	}
	k, err := os.ReadFile(filepath.Join(root, openRouterKeyFile))
	if os.IsNotExist(err) {
		return "", nil
	}
	return strings.TrimSpace(string(k)), err
}

func (b *OpenRouterBackend) runtime() *Runtime {
	u := b.URL
	if u == "" {
		u = OpenRouterURL
	}
	return &Runtime{Name: BackendOpenRouter, URL: u, Key: b.Key}
}

func (b *OpenRouterBackend) api() *OpenAIBackend { return &OpenAIBackend{Client: b.Client} }

// openRouterModel is an entry of OpenRouter's GET /models.
type openRouterModel struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	ContextLength int    `json:"context_length"`
	Architecture  struct {
		Input  []string `json:"input_modalities"`
		Output []string `json:"output_modalities"`
	} `json:"architecture"`
	Parameters []string `json:"supported_parameters"`
	Reasoning  struct {
		Mandatory bool `json:"mandatory"`
	} `json:"reasoning"`
}

// free: OpenRouter's free variants and its router among them. Not the price: models that cost nothing by the token
// may cost by the request.
func (m openRouterModel) free() bool {
	return strings.HasSuffix(m.ID, ":free") || m.ID == "openrouter/free"
}

// offers: the model is one of those chosen (Models).
func (b *OpenRouterBackend) offers(m openRouterModel) bool {
	if strings.TrimSpace(b.Models) == "" {
		return m.free()
	}
	for _, w := range strings.Split(b.Models, ",") {
		switch w = strings.TrimSpace(w); {
		case strings.EqualFold(w, "all"), strings.EqualFold(w, "free") && m.free(), strings.EqualFold(w, m.ID):
			return true
		}
	}
	return false
}

// Discover reads the model list, unless the last one is still good, and puts the models into the catalogue. When
// OpenRouter does not answer the models stay as they are.
func (b *OpenRouterBackend) Discover(ctx context.Context) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if !b.listed.IsZero() && time.Since(b.listed) < openRouterFresh {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	rt := b.runtime()
	var list struct {
		Data []openRouterModel `json:"data"`
	}
	if err := getJSON(ctx, b.api().client(), rt, rt.URL+"/models", &list); err != nil {
		return fmt.Errorf("openrouter: %w", err)
	}
	var out []*Model
	for _, d := range list.Data {
		// chats only: no pictures, music or speech
		if d.ID == "" || !slices.Equal(d.Architecture.Output, []string{"text"}) || !b.offers(d) {
			continue
		}
		name := d.Name
		if name == "" {
			name = d.ID
		}
		about := d.ID + ", in the cloud: what you write goes to OpenRouter and the model's provider"
		if d.ContextLength > 0 {
			about += fmt.Sprintf(" (context %d tokens)", d.ContextLength)
		}
		out = append(out, &Model{ID: strings.ToLower(BackendOpenRouter + "/" + d.ID), Name: name + " · OpenRouter",
			Kind: Chat, Backend: BackendOpenRouter, About: about, Here: true, Where: "OpenRouter (cloud)",
			Images: slices.Contains(d.Architecture.Input, "image"),
			served: &servedModel{Runtime: rt, Model: d.ID, thinking: openRouterThinking(d)}})
	}
	slices.SortStableFunc(out, func(x, y *Model) int { return strings.Compare(x.ID, y.ID) })
	b.Catalog.SetRuntime(BackendOpenRouter, out)
	b.listed = time.Now()
	return nil
}

// openRouterThinking is how a request of the model turns thinking on or off: OpenRouter's "reasoning", for the models
// that have it. Some cannot answer without thinking and refuse to have it turned off.
func openRouterThinking(m openRouterModel) func(body map[string]any, think bool) {
	can := slices.Contains(m.Parameters, "reasoning")
	return func(body map[string]any, think bool) {
		if can && (think || !m.Reasoning.Mandatory) {
			body["reasoning"] = map[string]any{"enabled": think}
		}
	}
}

// Watch keeps the model list fresh until ctx ends; every is how soon a failed read is tried again.
func (b *OpenRouterBackend) Watch(ctx context.Context, every time.Duration) {
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			_ = b.Discover(ctx)
		}
	}
}

func (b *OpenRouterBackend) Run(ctx context.Context, m *Model, r Request, _ string, emit Emit) error {
	if m.served == nil || m.Kind != Chat {
		return fmt.Errorf("%s: not a chat model of OpenRouter", m.ID)
	}
	return b.api().chat(ctx, m, r, emit)
}
