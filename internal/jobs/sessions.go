package jobs

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"sync"
	"time"

	"github.com/philipparndt/ai-connector/internal/engine"
)

// Private sessions (docs/api.md "Private sessions"; engine.Request.PrivateSession): a client's private chat whose
// rounds continue one prompt cache. The worker keeps a session's cache in memory only (the backend's,
// engine.SessionCacher) and drops it when
//
//   - the session is ended (EndSession: the client said so),
//   - it rested longer than its idle time (no round running, none since),
//   - the worker restarts (this registry is in memory only: a session it does not know starts cold),
//   - the backend needs the room (more sessions than it keeps, memory pressure, another model loaded).
//
// A session belongs to the client that opened it (or ran its first round): a job of another client that names it
// is refused (ErrForeignSession). Its id is 128 random bits; nothing of it is written anywhere or logged.

// DefaultSessionIdle is how long a private session may rest when its request does not say; MaxSessionIdle bounds
// what it may say.
var (
	DefaultSessionIdle = 10 * time.Minute
	MaxSessionIdle     = time.Hour
)

// maxSessions bounds the sessions a worker knows: more drop the one that rested longest (its cache with it).
const maxSessions = 256

// ErrForeignSession: a job names a private session of another client.
var ErrForeignSession = errors.New("the private session belongs to another client")

// ErrSessionID: a private session's id is 32 hex digits.
var ErrSessionID = errors.New("a private session's id is 32 hex digits (128 random bits)")

// NewSessionID is a private session's id: 128 random bits, 32 hex digits.
func NewSessionID() string {
	b := make([]byte, 16)
	if _, err := rand.Read(b); err != nil {
		panic(err) // crypto/rand does not fail on the systems this runs on
	}
	return hex.EncodeToString(b)
}

// ValidSessionID: id has the form of NewSessionID's.
func ValidSessionID(id string) bool {
	if len(id) != 32 {
		return false
	}
	_, err := hex.DecodeString(id)
	return err == nil
}

type privSession struct {
	client  string
	idle    time.Duration
	last    time.Time // the last round ended (or the session began)
	running int       // rounds queued or running
	timer   *time.Timer
}

type sessions struct {
	mu sync.Mutex
	m  map[string]*privSession
	// forget drops a session's caches in the backends (Manager.forgetSession)
	forget func(id string)
}

// SessionIdle is the idle time a request asks for (seconds), bounded: 0 the default.
func SessionIdle(seconds int) time.Duration {
	if seconds <= 0 {
		return DefaultSessionIdle
	}
	return min(time.Duration(seconds)*time.Second, MaxSessionIdle)
}

// open makes a session for client.
func (s *sessions) open(client string, idle time.Duration) string {
	id := NewSessionID()
	s.mu.Lock()
	s.addLocked(id, client, idle)
	s.mu.Unlock()
	return id
}

func (s *sessions) addLocked(id, client string, idle time.Duration) *privSession {
	if s.m == nil {
		s.m = map[string]*privSession{}
	}
	if len(s.m) >= maxSessions {
		s.evictLocked()
	}
	p := &privSession{client: client, idle: idle, last: time.Now()}
	p.timer = time.AfterFunc(idle, func() { s.expire(id) })
	s.m[id] = p
	return p
}

// evictLocked drops the session that rested longest (none running: none is dropped).
func (s *sessions) evictLocked() {
	var key string
	var old *privSession
	for k, p := range s.m {
		if p.running == 0 && (old == nil || p.last.Before(old.last)) {
			key, old = k, p
		}
	}
	if old != nil {
		old.timer.Stop()
		delete(s.m, key)
		go s.forget(key)
	}
}

// begin: a round of the session is queued. A session the worker does not know (its first round, or the worker
// restarted, or it expired) begins with it, the client's; one of another client is refused.
func (s *sessions) begin(id, client string, idle time.Duration) error {
	if !ValidSessionID(id) {
		return ErrSessionID
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.m[id]
	switch {
	case p == nil:
		p = s.addLocked(id, client, idle)
	case p.client != client:
		return ErrForeignSession
	}
	p.idle = idle
	p.running++
	p.timer.Stop()
	return nil
}

// finish: a round of the session ended (or was canceled). Of a session that ended meanwhile, the cache the round
// may have kept is dropped too.
func (s *sessions) finish(id string) {
	s.mu.Lock()
	p := s.m[id]
	if p != nil {
		p.running = max(p.running-1, 0)
		p.last = time.Now()
		if p.running == 0 {
			p.timer.Reset(p.idle)
		}
	}
	s.mu.Unlock()
	if p == nil {
		go s.forget(id)
	}
}

// expire ends a session that rested its idle time.
func (s *sessions) expire(id string) {
	s.mu.Lock()
	p := s.m[id]
	if p == nil || p.running > 0 {
		s.mu.Unlock()
		return
	}
	if rest := p.idle - time.Since(p.last); rest > 0 {
		p.timer.Reset(rest)
		s.mu.Unlock()
		return
	}
	delete(s.m, id)
	s.mu.Unlock()
	s.forget(id)
}

// end ends a session (its client said so); its cache goes (after a round that runs). ok: the worker knew it.
func (s *sessions) end(id string) bool {
	s.mu.Lock()
	p := s.m[id]
	if p != nil {
		p.timer.Stop()
		delete(s.m, id)
	}
	s.mu.Unlock()
	go s.forget(id)
	return p != nil
}

func (s *sessions) known(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.m[id] != nil
}

// OpenSession opens a private session for the client (its id, for the jobs' engine.Request.PrivateSession).
func (m *Manager) OpenSession(clientID string, idle time.Duration) string {
	return m.sessions.open(clientID, idle)
}

// EndSession ends a private session: its cache is dropped (after a round that runs). ok: it was open.
func (m *Manager) EndSession(id string) bool {
	if !ValidSessionID(id) {
		return false
	}
	return m.sessions.end(id)
}

// SessionOpen: the private session is open on this worker.
func (m *Manager) SessionOpen(id string) bool { return m.sessions.known(id) }

// forgetSession drops a session's cache in every backend that keeps them.
func (m *Manager) forgetSession(id string) {
	for _, b := range m.Backends {
		if c, ok := b.(engine.SessionCacher); ok {
			c.ForgetSession(id)
		}
	}
}
