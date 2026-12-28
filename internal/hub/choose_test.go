package hub

import "testing"

// workers differ in what they can run: a known model goes only to a worker whose catalogue lists it, however idle
// and big the others are
func TestChooseOnlyWorkersThatListTheModel(t *testing.T) {
	flux := catalogModel{ID: "flux2-klein-4b", Kind: "image", Backend: "mflux", Size: 16 << 30}
	ollama := catalogModel{ID: "ollama/qwen3:8b", Kind: "chat", Backend: "openai", Here: true}
	busy := "m1.1"
	mac := &node{id: "mac", known: true, routes: true, specs: Specs{RAMGB: 64},
		state: WorkerState{Running: &busy, Queued: 3}, models: []catalogModel{flux}}
	linux := &node{id: "linux", known: true, routes: true, specs: Specs{RAMGB: 128, OS: "Linux"},
		models: []catalogModel{ollama}}
	nodes := []*node{linux, mac}

	if n, ok := choose(nodes, linux, flux, true, nil); !ok || n != mac {
		t.Errorf("flux went to %v (ok %v), want the Mac", n, ok)
	}
	if n, ok := choose(nodes, mac, ollama, true, nil); !ok || n != linux {
		t.Errorf("the Ollama model went to %v (ok %v), want the Linux PC", n, ok)
	}
	if _, ok := choose([]*node{linux}, linux, flux, true, nil); ok {
		t.Error("flux was given to a worker that cannot run it")
	}
	// an unknown model (no worker lists it) is not filtered: the worker answers for itself
	if _, ok := choose(nodes, mac, catalogModel{ID: "nope"}, false, nil); !ok {
		t.Error("an unknown model found no worker")
	}
}

// The default chat model is the one a worker marks as its own default (its choice for its memory) when it has it,
// else the first chat model a worker has; never Claude Code or OpenRouter's.
func TestDefaultChat(t *testing.T) {
	small := catalogModel{ID: "qwen3.5-4b", Kind: "chat", Backend: "mlx-go", Here: true}
	big := catalogModel{ID: "qwen4-35b-a3b", Kind: "chat", Backend: "mlx-go", Here: true, Default: true}
	claude := catalogModel{ID: "claude-code/sonnet", Kind: "chat", Backend: "claude-code", Here: true}
	mac := &node{id: "mac", known: true, routes: true, models: []catalogModel{claude, small, big}}
	if m, ok := defaultChat(fleetModels([]*node{mac})); !ok || m.ID != "qwen4-35b-a3b" {
		t.Fatalf("default %q %v, want the worker's own", m.ID, ok)
	}
	// marked but not here (to be downloaded): the first one here
	big.Here = false
	mac.models = []catalogModel{claude, small, big}
	if m, ok := defaultChat(fleetModels([]*node{mac})); !ok || m.ID != "qwen3.5-4b" {
		t.Fatalf("default %q %v, want the first one here", m.ID, ok)
	}
	mac.models = []catalogModel{claude}
	if _, ok := defaultChat(fleetModels([]*node{mac})); ok {
		t.Fatal("Claude Code became the default")
	}
	mac.models = []catalogModel{{ID: "openrouter/z-ai/glm-5.3:free", Kind: "chat", Backend: "openrouter", Here: true, Default: true}}
	if _, ok := defaultChat(fleetModels([]*node{mac})); ok {
		t.Fatal("an OpenRouter model became the default")
	}
}
