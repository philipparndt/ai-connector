package hub

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

// Private jobs (docs/api.md "Private jobs"): a chat request marked "private": true, whose content — messages, tools,
// answer, tool calls — reaches nobody but its caller and is written to no disk. The worker does the keeping-away
// (internal/jobs/private.go: redacted in its lists and event stream, never in its history); the hub
//
//   - gives such a job only to a worker that says it knows private jobs (its /api/info) for a model the worker says
//     takes them (its /api/models) — an older worker would keep it like any job — and refuses it otherwise;
//   - reads the job's content from the answer of its submission (the worker's stream for the caller), never from the
//     workers' shared event stream, and passes it on to the caller only. Nothing of it is kept or logged here.

// privateHeader confirms a private request on its answer (engine.PrivateHeader; the hub does not import the engine).
const privateHeader = "X-AI-Connector-Private"

// privateRefusal: a private request that cannot be honoured (400, code private_unsupported).
func privateRefusal(format string, a ...any) *apiError {
	return &apiError{http.StatusBadRequest, "private_unsupported", fmt.Sprintf(format, a...)}
}

// takesPrivate: the worker knows private jobs and says it takes them for the model.
func (n *node) takesPrivate(id string) bool {
	n.mu.Lock()
	defer n.mu.Unlock()
	if !n.private {
		return false
	}
	for _, m := range n.models {
		if m.ID == id {
			return m.Private
		}
	}
	return false
}

func (n *node) knowsPrivate() bool {
	n.mu.Lock()
	defer n.mu.Unlock()
	return n.private
}

// privateNodes are the workers a private job for the model may go to.
func privateNodes(nodes []*node, id string) []*node {
	var out []*node
	for _, n := range nodes {
		if n.takesPrivate(id) {
			out = append(out, n)
		}
	}
	return out
}

// locationOf is where a model runs: "local" (on its worker) or "cloud" (the conversation leaves the worker), as the
// worker says; for a worker from before it said so, "cloud" for Claude Code and "" (not known) for the rest.
func locationOf(m catalogModel) string {
	switch {
	case m.Location != "":
		return m.Location
	case isClaudeModel(m):
		return "cloud"
	}
	return ""
}

// narrowPrivate leaves the workers a private job for the model may go to, or says why there is none.
func narrowPrivate(nodes []*node, m catalogModel) ([]*node, *apiError) {
	if isClaudeModel(m) {
		return nil, privateRefusal("%s does not take private requests: Claude Code keeps transcripts and sends the conversation to Anthropic", m.ID)
	}
	able := privateNodes(nodes, m.ID)
	if len(able) > 0 {
		return able, nil
	}
	lists := false // a worker that knows private jobs lists the model (and says no)
	for _, n := range nodes {
		_, _, _, models := n.snapshot()
		for _, x := range models {
			lists = lists || x.ID == m.ID && n.knowsPrivate()
		}
	}
	if lists {
		return nil, privateRefusal("%s does not take private requests (only chat models that run on the worker itself do)", m.ID)
	}
	return nil, privateRefusal("no connected worker that has %s knows private requests: update the worker", m.ID)
}

// placePrivate picks the worker for a private chat (v1Chat): never Claude Code, and only a worker that takes
// private jobs for the model. prefer: the worker a private session's rounds go to (sticky, private_sessions.go) —
// taken while it is connected, takes the model privately and has the room; otherwise any other.
func (s *Server) placePrivate(ctx context.Context, name, prefer string) (*chatRun, *apiError) {
	if strings.HasPrefix(strings.ToLower(strings.TrimSpace(name)), claudePrefix) {
		return nil, privateRefusal("%s does not take private requests: Claude Code keeps transcripts and sends the conversation to Anthropic",
			strings.ToLower(strings.TrimSpace(name)))
	}
	if prefer != "" {
		sticky := func(nodes []*node, m catalogModel) ([]*node, *apiError) {
			able, e := narrowPrivate(nodes, m)
			if e != nil {
				return nil, e
			}
			for _, n := range able {
				if n.id == prefer {
					return []*node{n}, nil
				}
			}
			return nil, &apiError{http.StatusConflict, "no_worker", "the session's worker is gone"}
		}
		if n, m, e := s.placeAmong(ctx, name, "chat", sticky); e == nil {
			return &chatRun{s: s, n: n, model: m.ID, private: true, since: time.Now().Unix()}, nil
		}
	}
	n, m, e := s.placeAmong(ctx, name, "chat", narrowPrivate)
	if e != nil {
		return nil, e
	}
	return &chatRun{s: s, n: n, model: m.ID, private: true, since: time.Now().Unix()}, nil
}

// placePrivateExcept picks another worker for a private chat than the one with the id gone (a private session's
// worker that cannot be reached).
func (s *Server) placePrivateExcept(ctx context.Context, name, gone string) (*node, *apiError) {
	n, _, e := s.placeAmong(ctx, name, "chat", func(nodes []*node, m catalogModel) ([]*node, *apiError) {
		able, e := narrowPrivate(nodes, m)
		if e != nil {
			return nil, e
		}
		var out []*node
		for _, n := range able {
			if n.id != gone {
				out = append(out, n)
			}
		}
		if len(out) == 0 {
			return nil, &apiError{http.StatusServiceUnavailable, "no_worker", "no other worker takes the model privately"}
		}
		return out, nil
	})
	return n, e
}

// privateStream is the answer of a private job's submission: the worker's stream of the job for its caller
// (web.Server.submitPrivate). Its events are the run's feed; the job as it had it last is the job (chatRun.get).
type privateStream struct {
	cancel context.CancelFunc
	body   io.Closer
	feed   *jobFeed

	mu     sync.Mutex
	last   json.RawMessage // the job as the stream had it last
	broken error           // the stream ended
}

// privateStart: how long a worker may take to answer a private submission with the job (as queued).
var privateStart = 30 * time.Second

// startPrivate submits a private job to the worker and reads the stream it answers with up to the job as queued:
// its id and state. A worker that answers otherwise (it does not know private jobs: it should not have been chosen)
// has the job taken back at once and the request fails.
func (s *Server) startPrivate(n *node, job map[string]any) (*privateStream, string, string, *apiError) {
	p, id, state, e, _ := s.startPrivateAt(n, job)
	return p, id, state, e
}

// startPrivateAt is startPrivate that also says whether the worker could not be reached (the job is not there:
// it may go elsewhere).
func (s *Server) startPrivateAt(n *node, job map[string]any) (*privateStream, string, string, *apiError, bool) {
	ctx, cancel := context.WithCancel(context.Background()) // the stream's life: ended by close
	start := time.AfterFunc(privateStart, cancel)
	defer start.Stop()
	b, _ := json.Marshal(job)
	resp, err := s.fleet.request(ctx, n, http.MethodPost, "/api/jobs", bytes.NewReader(b), "application/json")
	if err != nil {
		cancel()
		return nil, "", "", &apiError{http.StatusBadGateway, "worker_error", n.name + ": " + err.Error()}, true
	}
	p, id, state, e := s.readPrivateStart(n, resp, cancel)
	return p, id, state, e, false
}

// readPrivateStart reads a private submission's answer up to the job as queued (startPrivate).
func (s *Server) readPrivateStart(n *node, resp *http.Response, cancel context.CancelFunc) (*privateStream, string, string, *apiError) {
	fail := func(e *apiError) (*privateStream, string, string, *apiError) {
		cancel()
		resp.Body.Close()
		return nil, "", "", e
	}
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		msg := strings.TrimSpace(string(raw))
		if resp.StatusCode == http.StatusBadRequest {
			return fail(privateRefusal("%s", msg))
		}
		return fail(&apiError{http.StatusBadGateway, "worker_error", fmt.Sprintf("%s: %s %s", n.name, resp.Status, msg)})
	}
	if resp.Header.Get(privateHeader) != "1" || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		var j struct {
			ID string `json:"id"`
		}
		if json.Unmarshal(raw, &j) == nil && j.ID != "" {
			s.takeBack(n, j.ID)
		}
		return fail(privateRefusal("%s does not know private requests: update the worker", n.name))
	}
	p := &privateStream{cancel: cancel, body: resp.Body, feed: &jobFeed{own: true, ready: make(chan struct{}, 1)}}
	br := bufio.NewReaderSize(resp.Body, 64<<10)
	data, err := nextData(br)
	var u struct {
		JobID string `json:"jobId"`
		Job   *struct {
			State string `json:"state"`
		} `json:"job"`
	}
	if err == nil && (json.Unmarshal(data, &u) != nil || u.JobID == "" || u.Job == nil) {
		err = errors.New("no job id")
	}
	if err != nil {
		return fail(&apiError{http.StatusBadGateway, "worker_error", n.name + ": " + err.Error()})
	}
	p.note(data)
	if u.Job.State == "" {
		u.Job.State = "queued"
	}
	go p.read(br)
	return p, u.JobID, u.Job.State, nil
}

// takeBack stops and removes a job a worker took as a plain one though it was private.
func (s *Server) takeBack(n *node, id string) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	for _, call := range [][2]string{{http.MethodPost, "/api/jobs/" + id + "/cancel"}, {http.MethodDelete, "/api/jobs/" + id}} {
		if resp, err := s.fleet.request(ctx, n, call[0], call[1], nil, ""); err == nil {
			resp.Body.Close()
		}
	}
}

// nextData is the data of the stream's next event (comments and other lines are passed over).
func nextData(br *bufio.Reader) ([]byte, error) {
	for {
		line, err := br.ReadBytes('\n')
		if err != nil {
			return nil, err
		}
		if data, ok := bytes.CutPrefix(bytes.TrimRight(line, "\r\n"), []byte("data: ")); ok {
			return bytes.Clone(data), nil
		}
	}
}

// read passes the stream's events on to the feed until it ends.
func (p *privateStream) read(br *bufio.Reader) {
	for {
		data, err := nextData(br)
		if err != nil {
			p.mu.Lock()
			p.broken = err
			p.mu.Unlock()
			select { // whoever follows looks again
			case p.feed.ready <- struct{}{}:
			default:
			}
			return
		}
		p.note(data)
		p.feed.push(data)
	}
}

// note keeps the job of an update.
func (p *privateStream) note(data []byte) {
	var u struct {
		Job json.RawMessage `json:"job"`
	}
	if json.Unmarshal(data, &u) == nil && len(u.Job) > 0 && string(u.Job) != "null" {
		p.mu.Lock()
		p.last = u.Job
		p.mu.Unlock()
	}
}

// job is the job as the stream had it last; an error when the stream ended before the job did.
func (p *privateStream) job() (*chatJob, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	var j chatJob
	if err := json.Unmarshal(p.last, &j); err != nil {
		return nil, err
	}
	if p.broken != nil && !finished(j.State) {
		return nil, errors.New("the worker's stream of the private job ended before the job did")
	}
	return &j, nil
}

// close ends the stream (a job still running is canceled by its worker: its caller is gone).
func (p *privateStream) close() {
	p.cancel()
	p.body.Close()
}

// isPrivate: a job's "private" field asks for a private job — anything but absent, null and false (a value that is
// no boolean is refused by the worker; it is never taken as "not private").
func isPrivate(raw json.RawMessage) bool {
	s := string(bytes.TrimSpace(raw))
	return s != "" && s != "null" && s != "false"
}

// peekPrivate reads a job submission's body (which stays readable) and says whether it asks for a private job.
func peekPrivate(r *http.Request) bool {
	body, _ := io.ReadAll(io.LimitReader(r.Body, maxAPIBody))
	r.Body = io.NopCloser(bytes.NewReader(body))
	var req struct {
		Private json.RawMessage `json:"private"`
	}
	return json.Unmarshal(body, &req) == nil && isPrivate(req.Private)
}

// refusePrivate answers a private job of the native API that cannot be honoured.
func refusePrivate(w http.ResponseWriter, message string) {
	writeJSON(w, http.StatusBadRequest, map[string]string{"error": "private-unsupported", "message": message})
}
