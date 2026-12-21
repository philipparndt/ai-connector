package hub

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"net/http"
	"strings"
	"sync"
	"time"
)

// Private sessions (docs/api.md "Private sessions"): a client opens one for a private conversation
// (POST /v1/private-sessions) and names it on every private chat request of that conversation ("private_session").
// Its rounds then go to one worker (sticky), which keeps the conversation's prompt cache in its memory for the next
// round (internal/jobs/sessions.go, internal/llm/promptcache.go) — the session's own, never written anywhere, never
// read by another session — until the session ends: the client ends it (DELETE /v1/private-sessions/{id}), it rests
// longer than its idle time, the hub or the worker restarts, or the worker needs the room.
//
// Here a session is
//
//   - its id: 128 random bits, the client's handle; it is bound to the client (or device) that opened it: a request
//     of another that names it is refused (403 private_session_forbidden);
//   - the worker its rounds go to and the session's id there (another random id: a worker never sees the client's
//     handle, the client never the worker's). When that worker is gone or cannot take the model, the round goes to
//     another one with a new id there — it runs without a cache, it does not fail;
//   - an id the hub does not know (it restarted, the session expired or was ended) is not refused either: the round
//     runs in a new session, whose id the answer names (renewed) — the client uses that one from then on.
//
// Nothing of a session is written to disk or logged; it lives in this process.

// privateSessionHeader names a private session on a request (instead of the body's "private_session") and on the
// answer (the session the next round should name).
const privateSessionHeader = "X-AI-Connector-Private-Session"

// defaultPrivateSessionIdle: a session's idle time when the hub's configuration does not set one.
const defaultPrivateSessionIdle = 10 * time.Minute

// minPrivateSessionIdle: the shortest idle time a client may ask for.
const minPrivateSessionIdle = 30 * time.Second

// maxOwnSessions: the sessions one client (or device) may have open; another ends its longest-resting one.
const maxOwnSessions = 8

type hubSession struct {
	id, owner string
	idle      time.Duration
	last      time.Time
	running   int
	node      string // the worker its rounds go to (its id; "" none yet)
	worker    string // the session's id on that worker
	timer     *time.Timer
}

type privateSessions struct {
	s  *Server
	mu sync.Mutex
	m  map[string]*hubSession
}

func newSessionID() string {
	b := make([]byte, 16)
	if _, err := rand.Read(b); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b)
}

func validSessionID(id string) bool {
	if len(id) != 32 {
		return false
	}
	_, err := hex.DecodeString(id)
	return err == nil
}

// sessionOwner is who a session belongs to: the client token, or the device, the request came with.
func sessionOwner(r *http.Request) string {
	if c, ok := clientOf(r); ok {
		return "client:" + c.ID
	}
	return "device:" + deviceOf(r).ID
}

// idleFor is the idle time a client asks for (seconds; 0: the hub's), within the hub's.
func (s *Server) idleFor(seconds int) time.Duration {
	most := s.cfg.PrivateSessionIdle
	if most <= 0 {
		most = defaultPrivateSessionIdle
	}
	if seconds <= 0 {
		return most
	}
	return min(max(time.Duration(seconds)*time.Second, minPrivateSessionIdle), most)
}

// open makes a session for owner.
func (p *privateSessions) open(owner string, idle time.Duration) *hubSession {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.openLocked(owner, idle)
}

func (p *privateSessions) openLocked(owner string, idle time.Duration) *hubSession {
	if p.m == nil {
		p.m = map[string]*hubSession{}
	}
	var own []*hubSession
	for _, x := range p.m {
		if x.owner == owner {
			own = append(own, x)
		}
	}
	if len(own) >= maxOwnSessions {
		var old *hubSession
		for _, x := range own {
			if x.running == 0 && (old == nil || x.last.Before(old.last)) {
				old = x
			}
		}
		if old != nil {
			p.dropLocked(old)
		}
	}
	h := &hubSession{id: newSessionID(), owner: owner, idle: idle, last: time.Now()}
	id := h.id
	h.timer = time.AfterFunc(idle, func() { p.expire(id) })
	p.m[h.id] = h
	return h
}

// sessionUse is a round's session: its id (renewed: a new one for an id the hub did not know), the worker it should
// go to ("" any) and how long it may rest.
type sessionUse struct {
	id      string
	renewed bool
	node    string
	idle    time.Duration
}

// use begins a round of the session id for owner: refused for a session of another owner; an id not known is
// renewed (a new session).
func (p *privateSessions) use(owner, id string) (*sessionUse, *apiError) {
	if !validSessionID(id) {
		return nil, &apiError{http.StatusBadRequest, "private_session_invalid", "private_session: an id from POST /v1/private-sessions (32 hex digits)"}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	h := p.m[id]
	if h != nil && h.owner != owner {
		return nil, &apiError{http.StatusForbidden, "private_session_forbidden", "the private session belongs to another client"}
	}
	renewed := false
	if h == nil {
		h = p.openLocked(owner, p.s.idleFor(0))
		renewed = true
	}
	h.running++
	h.timer.Stop()
	return &sessionUse{id: h.id, renewed: renewed, node: h.node, idle: h.idle}, nil
}

// bind: the round goes to worker n. The session's id there: the one it has when it stays on n, else a new one (the
// old worker's is ended there).
func (p *privateSessions) bind(u *sessionUse, n *node) string {
	p.mu.Lock()
	defer p.mu.Unlock()
	h := p.m[u.id]
	if h == nil { // ended meanwhile: the round runs in a session of its own, which the worker ends when it rests
		return newSessionID()
	}
	if h.node != n.id || h.worker == "" {
		if h.node != "" && h.worker != "" {
			go p.s.endOnWorker(h.node, h.worker)
		}
		h.node, h.worker = n.id, newSessionID()
	}
	return h.worker
}

// done: a round of the session ended.
func (p *privateSessions) done(u *sessionUse) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if h := p.m[u.id]; h != nil {
		h.running = max(h.running-1, 0)
		h.last = time.Now()
		if h.running == 0 {
			h.timer.Reset(h.idle)
		}
	}
}

// end ends the session id of owner; an error for another's.
func (p *privateSessions) end(owner, id string) *apiError {
	p.mu.Lock()
	defer p.mu.Unlock()
	h := p.m[id]
	switch {
	case h == nil:
		return nil // ended already (or expired): it is ended
	case h.owner != owner:
		return &apiError{http.StatusForbidden, "private_session_forbidden", "the private session belongs to another client"}
	}
	p.dropLocked(h)
	return nil
}

// expire ends a session that rested its idle time.
func (p *privateSessions) expire(id string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	h := p.m[id]
	if h == nil || h.running > 0 {
		return
	}
	if rest := h.idle - time.Since(h.last); rest > 0 {
		h.timer.Reset(rest)
		return
	}
	p.dropLocked(h)
}

func (p *privateSessions) dropLocked(h *hubSession) {
	h.timer.Stop()
	delete(p.m, h.id)
	if h.node != "" && h.worker != "" {
		go p.s.endOnWorker(h.node, h.worker)
	}
}

func (p *privateSessions) count() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.m)
}

// endOnWorker ends a session on its worker (its cache goes), if the worker is connected. A worker that is gone
// dropped it with its memory.
func (s *Server) endOnWorker(nodeID, worker string) {
	for _, n := range s.fleet.list() {
		if n.id != nodeID {
			continue
		}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		if resp, err := s.fleet.request(ctx, n, http.MethodDelete, "/api/private-sessions/"+worker, nil, ""); err == nil {
			resp.Body.Close()
		}
		cancel()
	}
}

// v1OpenPrivateSession: POST /v1/private-sessions {"idle_seconds"?} → 201 {"id","object","idle_seconds"}.
func (s *Server) v1OpenPrivateSession(w http.ResponseWriter, r *http.Request) {
	var req struct {
		IdleSeconds int `json:"idle_seconds"`
	}
	if r.ContentLength != 0 {
		if e := readBody(w, r, &req); e != nil {
			e.openAI(w)
			return
		}
	}
	h := s.privSessions.open(sessionOwner(r), s.idleFor(req.IdleSeconds))
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, http.StatusCreated, map[string]any{"id": h.id, "object": "private_session", "idle_seconds": int(h.idle.Seconds())})
}

// v1EndPrivateSession: DELETE /v1/private-sessions/{id} → 204 (also for a session that is gone already); 403 for
// another client's.
func (s *Server) v1EndPrivateSession(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimSpace(r.PathValue("id"))
	if !validSessionID(id) {
		(&apiError{http.StatusBadRequest, "private_session_invalid", "an id from POST /v1/private-sessions (32 hex digits)"}).openAI(w)
		return
	}
	if e := s.privSessions.end(sessionOwner(r), id); e != nil {
		e.openAI(w)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}
