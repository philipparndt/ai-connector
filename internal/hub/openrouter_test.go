package hub

import "testing"

// A cloud model is offered to a board only when it was chosen, never as the default chat model.
func TestOpenRouterOnlyWhenChosen(t *testing.T) {
	cloud := catalogModel{ID: "openrouter/z-ai/glm-5.3:free", Name: "GLM", Kind: "chat", Backend: "openrouter", Here: true}
	pi := &node{id: "pi", name: "pi", known: true, routes: true, models: []catalogModel{cloud}}
	s := &Server{fleet: &fleet{}}
	nodes := []*node{pi}
	if a, ok := s.advertise(nodes, fleetModels(nodes), storedConnector{}, ConnectorAgent{}); ok {
		t.Errorf("offered without being chosen: %+v", a)
	}
	if a, ok := s.advertise(nodes, fleetModels(nodes), storedConnector{}, ConnectorAgent{Model: cloud.ID}); !ok || a.Model != cloud.ID {
		t.Errorf("chosen and not offered: %+v", a)
	}
}
