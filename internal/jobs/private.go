package jobs

import (
	"errors"
	"fmt"
	"os"
	"sync"

	"github.com/philipparndt/ai-connector/internal/engine"
	"github.com/philipparndt/ai-connector/internal/llm"
)

// Private jobs (docs/api.md "Private jobs"; engine.Request.Private): a chat whose content — its messages and tools,
// the answer, the thinking, the tool calls, the logs — goes to its caller only and is never written to disk.
//
//   - Its caller follows it on a feed of its own (Follow, from SubmitPrivate): every state and every event, in full.
//   - Everyone else — the job lists (Jobs, Job), the subscribers (Subscribe: the event streams of the web app, the
//     TUI, the server) — gets a redacted job (redacted): who, which model, its state and times, token counts. None
//     of its events.
//   - It is never in history.json (save), and when it ends it leaves the list and its content is dropped
//     (endPrivate): nothing of it survives the job, or a restart.

// ErrPrivate: a private job has to be followed by its caller (SubmitPrivate) — nobody else could read its answer.
var ErrPrivate = errors.New("a private job is followed by its caller: submit it with SubmitPrivate")

// privateStats are the statistics a redacted job keeps: numbers about the tokens, nothing of the text.
var privateStats = []string{"promptTokens", "cachedTokens", "tokens", "maxTokens", "tokensPerSecond", "firstTokenSeconds"}

// Follow is a private job's feed for its caller: every update of the job in full, none dropped (the queue is
// bounded by the job's own events). Ready says when there is something to Take.
type Follow struct {
	mu     sync.Mutex
	q      []Update
	ended  bool // the job is over: nothing more comes
	closed bool // the caller went away: nothing more is kept
	ready  chan struct{}
}

func newFollow() *Follow { return &Follow{ready: make(chan struct{}, 1)} }

// Ready gets a value when updates wait or the job has ended.
func (f *Follow) Ready() <-chan struct{} { return f.ready }

// Take is what came since the last Take; ended: the job is over and this was the last of it.
func (f *Follow) Take() (us []Update, ended bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	us, f.q = f.q, nil
	return us, f.ended
}

// Close ends the feed from the caller's side (it went away): what waits is dropped, nothing more is kept.
func (f *Follow) Close() {
	f.mu.Lock()
	f.q, f.closed = nil, true
	f.mu.Unlock()
}

func (f *Follow) push(u Update) {
	f.mu.Lock()
	if !f.closed {
		f.q = append(f.q, u)
	}
	f.mu.Unlock()
	f.signal()
}

func (f *Follow) end() {
	f.mu.Lock()
	f.ended = true
	f.mu.Unlock()
	f.signal()
}

func (f *Follow) signal() {
	select {
	case f.ready <- struct{}{}:
	default:
	}
}

// SubmitPrivate queues a private chat (the request is made private) and returns the feed its caller follows it on.
// It refuses what cannot be kept private (checkPrivate).
func (m *Manager) SubmitPrivate(r engine.Request) (*Job, *Follow, error) {
	r.Private = true
	f := newFollow()
	j, err := m.submit(r, f)
	if err != nil {
		return nil, nil, err
	}
	return j, f, nil
}

// checkPrivate refuses a private request that cannot be honoured, and reduces it to what a plain chat takes (so
// nothing else of it is kept anywhere):
//
//   - a model that does not take private jobs (engine.Privacy: Claude Code, a runtime at another host, every kind
//     but chat — their results are files);
//   - images (they are kept as files), a zone (its tools reach the web or write files), a follow-up of a kept chat.
func checkPrivate(md *engine.Model, r *engine.Request) error {
	if ok, where := engine.Privacy(md); !ok {
		switch {
		case md.Backend == engine.BackendClaudeCode:
			return fmt.Errorf("%s does not take private jobs: Claude Code keeps transcripts and sends the conversation to Anthropic", md.ID)
		case where == engine.LocationCloud:
			return fmt.Errorf("%s does not take private jobs: the conversation would leave this computer", md.ID)
		}
		return fmt.Errorf("%s does not take private jobs (chat models on this computer only)", md.ID)
	}
	switch {
	case llm.HasImages(r.Messages) || len(r.Images) > 0:
		return errors.New("a private job takes no images (they would be kept as files)")
	case r.Zone != "":
		return errors.New("a private job takes no zone (its tools reach the web or write files)")
	case r.Parent != "":
		return errors.New("a private job continues no other job: send the whole conversation")
	case len(r.Messages) == 0:
		return errors.New("no messages")
	case r.PrivateSession != "" && !ValidSessionID(r.PrivateSession):
		return ErrSessionID
	}
	*r = engine.Request{Model: r.Model, Private: true, PrivateSession: r.PrivateSession, PrivateSessionIdle: r.PrivateSessionIdle,
		Messages: r.Messages, Tools: r.Tools,
		Temperature: r.Temperature, TopP: r.TopP, TopK: r.TopK, PresencePenalty: r.PresencePenalty, Greedy: r.Greedy,
		MaxTokens: r.MaxTokens, Think: r.Think, Client: r.Client, ClientID: r.ClientID}
	return nil
}

// redacted is a private job as everyone but its caller sees it: who runs what, its state and times and the token
// counts — nothing of the request or the answer, no status line, log or error text of the run.
func (j *Job) redacted() *Job {
	r := &Job{ID: j.ID, Model: j.Model, Name: j.Name, Kind: j.Kind, Private: true, State: j.State,
		Created: j.Created, Started: j.Started, Finished: j.Finished, Status: string(j.State), Ahead: j.Ahead,
		Request: engine.Request{Model: j.Request.Model, Private: true, Client: j.Request.Client, ClientID: j.Request.ClientID}}
	if j.State == Failed {
		r.Error = "a private job failed (its caller has the reason)"
	}
	for _, k := range privateStats {
		switch v := j.Stats[k].(type) {
		case int, int64, float32, float64:
			if r.Stats == nil {
				r.Stats = map[string]any{}
			}
			r.Stats[k] = v
		}
	}
	return r
}

// forCaller is a private job as its caller's feed carries it: everything of the run, and of the request what a
// redacted job has (the caller sent the messages itself).
func (j *Job) forCaller() *Job {
	c := j.clone()
	c.Request = engine.Request{Model: j.Request.Model, Private: true, Client: j.Request.Client, ClientID: j.Request.ClientID}
	return c
}

// shown is a job as the lists and the subscribers get it: a private one redacted.
func (j *Job) shown() *Job {
	if j.Private {
		return j.redacted()
	}
	return j
}

// endPrivate takes a private job that is over out of the list and drops its content: nothing of it stays in memory
// (its caller got the last update on its feed). The lists' and streams' readers hear that it is gone.
func (m *Manager) endPrivate(j *Job) {
	m.mu.Lock()
	for i, o := range m.jobs {
		if o == j {
			m.jobs = append(m.jobs[:i], m.jobs[i+1:]...)
			break
		}
	}
	f := m.follows[j.ID]
	delete(m.follows, j.ID)
	session := j.Request.PrivateSession
	j.Request = engine.Request{Model: j.Model, Private: true}
	j.Text, j.Status, j.Error, j.Problem = "", "", "", nil
	j.Tools, j.Logs, j.Result, j.Stats = nil, nil, nil, nil
	m.mu.Unlock()
	if session != "" {
		m.sessions.finish(session)
	}
	if f != nil {
		f.end()
	}
	m.publish(Update{JobID: j.ID})
}

// tighten makes the history readable by its user only: a file from before that (0644) keeps its mode otherwise.
func (m *Manager) tighten() {
	_ = os.MkdirAll(m.Dir, 0o700)
	_ = os.Remove(m.historyPath() + ".tmp") // a leftover would keep its mode too
	if st, err := os.Stat(m.historyPath()); err == nil && st.Mode().Perm()&0o077 != 0 {
		_ = os.Chmod(m.historyPath(), 0o600)
	}
}
