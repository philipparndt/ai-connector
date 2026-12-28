package engine

import (
	"net"
	"net/url"
	"strings"
)

// Where a model runs (Model.Location).
const (
	LocationLocal = "local" // on this machine: the built-in engines, a runtime on a loopback address
	LocationCloud = "cloud" // the conversation leaves this machine: Claude Code, OpenRouter, a runtime at another host
)

// PrivateHeader confirms a private job on the response of its submission (the worker's and the server's): a server
// from before private jobs ignores the request's field and does not send it, so a caller that misses it stops.
const PrivateHeader = "X-AI-Connector-Private"

// Privacy says whether a model takes private jobs (Request.Private) and where it runs. Private jobs are chats on a
// backend that keeps nothing of them on this machine and sends nothing off it:
//
//   - the built-in chat models (MLX, in this process): yes;
//   - a local runtime's models (Ollama, LM Studio, llama.cpp, vLLM) at a loopback address: yes — the connector only
//     forwards the request and keeps nothing; what the runtime itself logs or keeps is its own business
//     (docs/api.md);
//   - a runtime at another host: no (the conversation leaves this machine);
//   - Claude Code: no (it keeps transcripts and sends the conversation to Anthropic);
//   - OpenRouter: no (the conversation goes to OpenRouter and the model's provider);
//   - everything else (other kinds write their results to files; a backend not known here): no.
func Privacy(m *Model) (private bool, location string) {
	location = LocationLocal
	switch {
	case m.Backend == BackendClaudeCode || strings.HasPrefix(m.ID, BackendClaudeCode+"/"):
		return false, LocationCloud
	case m.Backend == BackendOpenRouter:
		return false, LocationCloud
	case m.Backend == BackendOpenAI:
		if m.served == nil || !loopback(m.served.URL) {
			return false, LocationCloud
		}
		return m.Kind == Chat, location
	case m.Backend == "mlx-go":
		return m.Kind == Chat, location
	}
	return false, location
}

// WithPrivacy is the models as a list shows them: copies with Private and Location set.
func WithPrivacy(ms []*Model) []*Model {
	out := make([]*Model, len(ms))
	for i, m := range ms {
		c := *m
		c.Private, c.Location = Privacy(m)
		out[i] = &c
	}
	return out
}

// loopback: the URL's host is this machine (localhost or a loopback address).
func loopback(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	host := u.Hostname()
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// SessionCacher is a backend that keeps private sessions' prompt caches (ChatBackend): ForgetSession drops one (the
// session ended, went idle, or its client said so). A backend that does not keep them (a runtime's: the runtime
// keeps its own prefix cache, docs/api.md) is not one.
type SessionCacher interface {
	ForgetSession(id string)
}

// Session cache states (the "sessionCache" statistic of a private session's round): warm, the backend has the
// session's cache and the round continues it; cold, it has none (the session's first round, or its cache was
// dropped: the worker restarted, the model was swapped, memory ran short) and the conversation is read in full.
const (
	SessionWarm = "warm"
	SessionCold = "cold"
)

// SessionStats is the statistics event a private session's round starts with: whether it continues the session's
// cache. Numbers and a word, nothing of the conversation.
func SessionStats(warm bool) Event {
	state := SessionCold
	if warm {
		state = SessionWarm
	}
	return Event{Type: "stats", Data: map[string]any{"sessionCache": state}}
}
