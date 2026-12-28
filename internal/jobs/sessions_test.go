package jobs

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/philipparndt/ai-connector/internal/engine"
)

// cacher stands in for the built-in chat engine's private session caches (engine.ChatBackend, llm.promptCaches): a
// round of a session says whether the session's cache is there and keeps one; ForgetSession drops it.
type cacher struct {
	echo
	mu     sync.Mutex
	caches map[string]bool
	forgot []string
}

func newCacher() *cacher { return &cacher{echo: echo{name: "mlx-go"}, caches: map[string]bool{}} }

func (c *cacher) Run(ctx context.Context, m *engine.Model, r engine.Request, out string, emit engine.Emit) error {
	if r.PrivateSession != "" {
		c.mu.Lock()
		warm := c.caches[r.PrivateSession]
		c.mu.Unlock()
		emit(engine.SessionStats(warm))
	}
	err := c.echo.Run(ctx, m, r, out, emit)
	if r.PrivateSession != "" {
		c.mu.Lock()
		c.caches[r.PrivateSession] = true
		c.mu.Unlock()
	}
	return err
}

func (c *cacher) ForgetSession(id string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.caches, id)
	c.forgot = append(c.forgot, id)
}

func (c *cacher) has(id string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.caches[id]
}

// round runs one private round of a session for a client and says whether it continued the session's cache.
func round(t *testing.T, m *Manager, session, client, said string) (string, error) {
	t.Helper()
	_, feed, err := m.SubmitPrivate(engine.Request{Model: "local-chat", Messages: chatOf(said), PrivateSession: session, ClientID: client})
	if err != nil {
		return "", err
	}
	cache := ""
	for _, u := range follow(t, feed) {
		if u.Event != nil && u.Event.Type == "stats" {
			if s, ok := u.Event.Data["sessionCache"].(string); ok {
				cache = s
			}
		}
		if u.Job != nil && (u.Job.Request.PrivateSession != "" || u.Job.redacted().Stats["sessionCache"] != nil ||
			u.Job.redacted().Request.PrivateSession != "") {
			t.Fatalf("the job shows its session: %+v", u.Job)
		}
	}
	return cache, nil
}

func waitUntil(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); !ok(); time.Sleep(5 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("timed out: " + what)
		}
	}
}

// A private session's rounds continue its cache; another session's and another client's never see it; a foreign
// client is refused; the session's id has to be one of 128 bits; a plain job takes no session.
func TestPrivateSessionIsolation(t *testing.T) {
	dir := t.TempDir()
	c := newCacher()
	m := sessionSetup(t, dir, c)

	a := m.OpenSession("app-a", time.Minute)
	b := m.OpenSession("app-b", time.Minute)
	if !ValidSessionID(a) || a == b || !m.SessionOpen(a) {
		t.Fatalf("session ids %q %q", a, b)
	}
	for i, want := range []string{engine.SessionCold, engine.SessionWarm, engine.SessionWarm} {
		got, err := round(t, m, a, "app-a", "round")
		if err != nil || got != want {
			t.Fatalf("round %d of a: %q %v, want %q", i, got, err, want)
		}
	}
	// b's first round finds no cache: a's is a's own
	if got, err := round(t, m, b, "app-b", "other"); err != nil || got != engine.SessionCold {
		t.Fatalf("b's first round: %q %v", got, err)
	}
	// app-b naming a's session is refused, and a's cache stays a's
	if _, err := round(t, m, a, "app-b", "steal"); !errors.Is(err, ErrForeignSession) {
		t.Fatalf("a foreign session: %v", err)
	}
	if !c.has(a) {
		t.Fatal("a refused job touched the session")
	}
	for _, bad := range []string{"abc", strings.Repeat("z", 32), a + "00"} {
		if _, err := round(t, m, bad, "app-a", "x"); !errors.Is(err, ErrSessionID) {
			t.Fatalf("session id %q: %v", bad, err)
		}
	}
	if _, err := m.Submit(engine.Request{Model: "local-chat", Messages: chatOf("plain"), PrivateSession: a, ClientID: "app-a"}); err == nil {
		t.Fatal("a plain job took a private session")
	}
	// a session the worker does not know (its client's handle on another worker, a restart): it begins, cold
	n := NewSessionID()
	if got, err := round(t, m, n, "app-a", "new"); err != nil || got != engine.SessionCold || !m.SessionOpen(n) {
		t.Fatalf("an unknown session: %q %v", got, err)
	}
	settled(t, m)
}

// Ended by its client, the session's cache goes at once (after a round that runs); the next round with the id starts
// cold. Idle past its time, the same. Nothing of it is on disk; after a restart no session is known.
func TestPrivateSessionEnds(t *testing.T) {
	const marker = "MARKER-session-9c1e"
	dir := t.TempDir()
	c := newCacher()
	m := sessionSetup(t, dir, c)

	// explicit end
	a := m.OpenSession("app", time.Minute)
	round(t, m, a, "app", marker)
	if !c.has(a) {
		t.Fatal("no cache after a round")
	}
	if !m.EndSession(a) || m.SessionOpen(a) {
		t.Fatal("the session did not end")
	}
	waitUntil(t, "the ended session's cache dropped", func() bool { return !c.has(a) })
	if got, _ := round(t, m, a, "app", marker); got != engine.SessionCold {
		t.Fatalf("after the end: %q", got)
	}

	// ended while a round runs: the cache that round keeps goes when it ends
	hold := make(chan struct{})
	c.echo.hold = hold
	_, feed, err := m.SubmitPrivate(engine.Request{Model: "local-chat", Messages: chatOf(marker), PrivateSession: a, ClientID: "app"})
	if err != nil {
		t.Fatal(err)
	}
	waitUntil(t, "the round running", func() bool { js := m.Jobs(); return len(js) == 1 && js[0].State == Running })
	m.EndSession(a)
	close(hold)
	follow(t, feed)
	c.echo.hold = nil
	waitUntil(t, "the cache of the round that ran during the end dropped", func() bool { return !c.has(a) })

	// idle expiry: the worker's own timer (the hub's request says the idle time; here the default)
	defer func(d time.Duration) { DefaultSessionIdle = d }(DefaultSessionIdle)
	DefaultSessionIdle = 80 * time.Millisecond
	b := NewSessionID()
	round(t, m, b, "app", marker)
	if !c.has(b) || !m.SessionOpen(b) {
		t.Fatal("no session after its first round")
	}
	waitUntil(t, "the idle session expired", func() bool { return !m.SessionOpen(b) && !c.has(b) })

	// a session opened and never used expires too
	o := m.OpenSession("app", 50*time.Millisecond)
	waitUntil(t, "the unused session expired", func() bool { return !m.SessionOpen(o) })

	// nothing of the sessions on disk: not their ids, not the conversation
	settled(t, m)
	for _, id := range []string{a, b, o} {
		noTrace(t, dir, marker, id)
		if hits := filesContaining(t, dir, id); len(hits) > 0 {
			t.Fatalf("the session id is in %v", hits)
		}
	}

	// a restart: the worker knows no session; the client's next round starts cold (the backend's memory is new)
	keep := NewSessionID()
	round(t, m, keep, "app", marker)
	settled(t, m)
	c2 := newCacher()
	m2 := sessionSetup(t, dir, c2)
	if m2.SessionOpen(keep) {
		t.Fatal("a session survived the restart")
	}
	if got, _ := round(t, m2, keep, "app", marker); got != engine.SessionCold {
		t.Fatalf("after a restart: %q", got)
	}
	settled(t, m2)
}

// sessionSetup is privateSetup with the cacher as the built-in chat engine.
func sessionSetup(t *testing.T, dir string, c *cacher) *Manager {
	t.Helper()
	cat := &engine.Catalog{Models: []*engine.Model{{ID: "local-chat", Kind: engine.Chat, Backend: "mlx-go"}}}
	m := New(cat, []engine.Backend{c}, dir)
	settle(t, m)
	return m
}

func filesContaining(t *testing.T, dir, s string) []string {
	t.Helper()
	var hits []string
	filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if b, err := os.ReadFile(p); err == nil && strings.Contains(string(b), s) {
			hits = append(hits, p)
		}
		return nil
	})
	return hits
}

// The idle time a request asks for: the default for none, bounded above.
func TestSessionIdle(t *testing.T) {
	if SessionIdle(0) != DefaultSessionIdle || SessionIdle(30) != 30*time.Second || SessionIdle(1<<30) != MaxSessionIdle {
		t.Fatalf("SessionIdle: %v %v %v", SessionIdle(0), SessionIdle(30), SessionIdle(1<<30))
	}
}
