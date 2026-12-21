package hub

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/philipparndt/ai-connector/internal/engine"
	"github.com/philipparndt/ai-connector/internal/jobs"
	"github.com/philipparndt/ai-connector/internal/prompts"
	"github.com/philipparndt/ai-connector/internal/web"
)

// sessionChat stands in for the built-in chat engine with its private sessions' caches (engine.ChatBackend): a
// round of a session says whether the session's cache is there (warm) and keeps one; ForgetSession drops it.
type sessionChat struct {
	*fakeChat
	mu     sync.Mutex
	caches map[string]bool
	ids    []string // the worker's session ids of the rounds it ran
}

func (c *sessionChat) Name() string { return "mlx-go" }

func (c *sessionChat) Run(ctx context.Context, m *engine.Model, r engine.Request, out string, emit engine.Emit) error {
	if r.PrivateSession != "" {
		c.mu.Lock()
		warm := c.caches[r.PrivateSession]
		c.ids = append(c.ids, r.PrivateSession)
		c.mu.Unlock()
		emit(engine.SessionStats(warm))
		emit(engine.Event{Type: "stats", Data: map[string]any{"cachedTokens": map[bool]int{true: 5}[warm]}})
	}
	err := c.fakeChat.Run(ctx, m, r, out, emit)
	if r.PrivateSession != "" {
		c.mu.Lock()
		c.caches[r.PrivateSession] = true
		c.mu.Unlock()
	}
	return err
}

func (c *sessionChat) ForgetSession(id string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.caches, id)
}

func (c *sessionChat) rounds() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.ids)
}

func (c *sessionChat) lastID() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.ids) == 0 {
		return ""
	}
	return c.ids[len(c.ids)-1]
}

type sessionMac struct {
	mgr  *jobs.Manager
	dir  string
	chat *sessionChat
	stop func()
}

func startSessionMac(t *testing.T, base, token string) *sessionMac {
	t.Helper()
	cat := &engine.Catalog{Models: []*engine.Model{
		{ID: "local-chat", Name: "Local", Kind: engine.Chat, Backend: "mlx-go", Size: gib, Here: true},
	}}
	m := &sessionMac{dir: t.TempDir(), chat: &sessionChat{fakeChat: &fakeChat{}, caches: map[string]bool{}}}
	m.mgr = jobs.New(cat, []engine.Backend{m.chat}, m.dir)
	api := withRAM((&web.Server{Jobs: m.mgr, Prompts: prompts.Open(m.dir), Version: "test"}).Handler(), 64)
	m.stop, _ = connectWorkerWith(t, base, token, api)
	t.Cleanup(func() {
		m.stop()
		for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline) && !m.mgr.Settled(); time.Sleep(5 * time.Millisecond) {
		}
	})
	return m
}

type sessionAnswer struct {
	code    int
	header  http.Header
	body    string
	session struct {
		ID      string
		Renewed bool
		Cache   string
	}
	cached int
}

// ask sends one private round (not streamed) naming the session.
func ask(t *testing.T, base, token, session string) sessionAnswer {
	t.Helper()
	body := `{"model":"local-chat","private":true,"private_session":"` + session + `","messages":[{"role":"user","content":"hi"}]}`
	r := do(t, "POST", base+"/v1/chat/completions", token, strings.NewReader(body))
	defer r.Body.Close()
	b, _ := io.ReadAll(r.Body)
	a := sessionAnswer{code: r.StatusCode, header: r.Header, body: string(b)}
	var out struct {
		PrivateSession *struct {
			ID      string
			Renewed bool
			Cache   string
		} `json:"private_session"`
		Usage struct {
			Details struct {
				Cached int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		}
	}
	json.Unmarshal(b, &out)
	if out.PrivateSession != nil {
		a.session = *out.PrivateSession
	}
	a.cached = out.Usage.Details.Cached
	return a
}

func openSession(t *testing.T, base, token, body string) (string, int) {
	t.Helper()
	code, b := post(t, base+"/v1/private-sessions", token, body)
	if code != http.StatusCreated {
		t.Fatalf("open a private session: %d %s", code, b)
	}
	var out struct {
		ID          string
		Object      string
		IdleSeconds int `json:"idle_seconds"`
	}
	json.Unmarshal(b, &out)
	if !validSessionID(out.ID) || out.Object != "private_session" {
		t.Fatalf("a private session: %s", b)
	}
	return out.ID, out.IdleSeconds
}

// Private sessions end to end: advertised; the rounds of one go to one worker (sticky) and continue its cache there;
// streamed, the answer says the session at once and whether the cache was used; another client's session is
// refused; ended by its client, the cache goes on the worker; an id the hub does not know (a restart, an end) runs in
// a new session it names; when the worker is gone, the round runs on another, without a cache, and does not fail.
func TestPrivateSessions(t *testing.T) {
	defer func(d time.Duration) { chatPoll = d }(chatPoll)
	chatPoll = 200 * time.Millisecond
	hubDir := t.TempDir()
	_, srv := newHub(t, hubDir)
	base := srv.URL
	device := signIn(t, base, "laptop")
	_, alice := makeClient(t, base, device, "passcraft")
	_, bob := makeClient(t, base, device, "other-app")
	_, w1 := enroll(t, base, device, "Mac A")
	_, w2 := enroll(t, base, device, "Mac B")
	macA := startSessionMac(t, base, w1)
	macB := startSessionMac(t, base, w2)

	var caps struct {
		PrivateSessions    bool
		PrivateSessionIdle int `json:"privateSessionIdleSeconds"`
	}
	decode(t, do(t, "GET", base+"/api/capabilities", alice, nil), &caps)
	if !caps.PrivateSessions || caps.PrivateSessionIdle != 600 {
		t.Fatalf("capabilities: %+v", caps)
	}

	id, idle := openSession(t, base, alice, "")
	if idle != 600 {
		t.Fatalf("idle %d", idle)
	}
	if _, short := openSession(t, base, alice, `{"idle_seconds":60}`); short != 60 {
		t.Fatalf("a shorter idle time: %d", short)
	}
	if _, long := openSession(t, base, alice, `{"idle_seconds":99999}`); long != 600 {
		t.Fatalf("a longer idle time than the hub's: %d", long)
	}

	// round after round: one worker, cold first, then warm
	var first *sessionMac
	for i := range 4 {
		a := ask(t, base, alice, id)
		want := engine.SessionWarm
		if i == 0 {
			want = engine.SessionCold
		}
		if a.code != 200 || a.header.Get(privateHeader) != "1" || a.header.Get(privateSessionHeader) != id ||
			a.session.ID != id || a.session.Renewed || a.session.Cache != want || (want == engine.SessionWarm) != (a.cached > 0) {
			t.Fatalf("round %d: %d %+v cached %d %s", i, a.code, a.session, a.cached, a.body)
		}
		if i == 0 {
			first = macA
			if macB.chat.rounds() == 1 {
				first = macB
			}
		}
		if first.chat.rounds() != i+1 {
			t.Fatalf("round %d did not go to the session's worker (A %d, B %d)", i, macA.chat.rounds(), macB.chat.rounds())
		}
	}
	other := macB
	if first == macB {
		other = macA
	}
	workerID := first.chat.lastID()
	if workerID == id || !first.mgr.SessionOpen(workerID) {
		t.Fatal("the worker's session id is the client's, or the worker does not know it")
	}

	// streamed: the session in the header and the first chunk, the cache state in a chunk of its own, the usage
	req, _ := http.NewRequest("POST", base+"/v1/chat/completions", strings.NewReader(
		`{"model":"local-chat","private":true,"stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Authorization", "Bearer "+alice)
	req.Header.Set(privateSessionHeader, id) // the header names it as well as the field
	r, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	if r.Header.Get(privateSessionHeader) != id || r.Header.Get(privateHeader) != "1" {
		t.Fatalf("stream headers: %v", r.Header)
	}
	var chunks []map[string]any
	br := bufio.NewReader(r.Body)
	for {
		line, err := br.ReadString('\n')
		if d, ok := strings.CutPrefix(strings.TrimSpace(line), "data: "); ok && d != "[DONE]" {
			var c map[string]any
			json.Unmarshal([]byte(d), &c)
			chunks = append(chunks, c)
		}
		if err != nil {
			break
		}
	}
	r.Body.Close()
	if len(chunks) < 3 {
		t.Fatalf("chunks: %v", chunks)
	}
	ps := func(c map[string]any) map[string]any { m, _ := c["private_session"].(map[string]any); return m }
	if p := ps(chunks[0]); chunks[0]["private"] != true || p == nil || p["id"] != id || p["cache"] != nil {
		t.Fatalf("first chunk: %v", chunks[0])
	}
	if p := ps(chunks[1]); p == nil || p["cache"] != engine.SessionWarm {
		t.Fatalf("the cache chunk: %v", chunks[1])
	}
	last := chunks[len(chunks)-1]
	usage, _ := last["usage"].(map[string]any)
	details, _ := usage["prompt_tokens_details"].(map[string]any)
	if p := ps(last); p == nil || p["cache"] != engine.SessionWarm || details["cached_tokens"] != float64(5) {
		t.Fatalf("last chunk: %v", last)
	}
	if first.chat.rounds() != 5 {
		t.Fatal("the streamed round went elsewhere")
	}

	// another client: refused, for a round and for the end; alice's session stays
	if a := ask(t, base, bob, id); a.code != http.StatusForbidden || !strings.Contains(a.body, "private_session_forbidden") {
		t.Fatalf("a foreign session: %d %s", a.code, a.body)
	}
	if r := do(t, "DELETE", base+"/v1/private-sessions/"+id, bob, nil); r.StatusCode != http.StatusForbidden {
		t.Fatalf("a foreign end: %d", r.StatusCode)
	}
	if first.chat.rounds() != 5 || !first.mgr.SessionOpen(workerID) {
		t.Fatal("a refused request touched the session")
	}
	// malformed, and not private
	if a := ask(t, base, alice, "nope"); a.code != http.StatusBadRequest {
		t.Fatalf("a malformed id: %d", a.code)
	}
	if code, b := post(t, base+"/v1/chat/completions", alice, `{"model":"local-chat","private_session":"`+id+`","messages":[{"role":"user","content":"hi"}]}`); code != http.StatusBadRequest {
		t.Fatalf("a session without private: %d %s", code, b)
	}

	// the worker is gone: the round runs on the other one, cold, and does not fail
	first.stop()
	a := ask(t, base, alice, id)
	if a.code != 200 || a.session.ID != id || a.session.Cache != engine.SessionCold || other.chat.rounds() != 1 {
		t.Fatalf("after the worker went: %d %+v (other ran %d) %s", a.code, a.session, other.chat.rounds(), a.body)
	}
	moved := other.chat.lastID()
	if moved == workerID {
		t.Fatal("the session kept its id on another worker")
	}
	if a := ask(t, base, alice, id); a.session.Cache != engine.SessionWarm || other.chat.rounds() != 2 {
		t.Fatalf("the next round: %+v", a.session)
	}

	// ended by its client: gone on the hub and the worker (its cache with it)
	if r := do(t, "DELETE", base+"/v1/private-sessions/"+id, alice, nil); r.StatusCode != http.StatusNoContent {
		t.Fatalf("end: %d", r.StatusCode)
	}
	waitFor(t, "the worker's session ended", func() bool { return !other.mgr.SessionOpen(moved) })
	other.chat.mu.Lock()
	cached := other.chat.caches[moved]
	other.chat.mu.Unlock()
	if cached {
		t.Fatal("the ended session's cache is still there")
	}
	if r := do(t, "DELETE", base+"/v1/private-sessions/"+id, alice, nil); r.StatusCode != http.StatusNoContent {
		t.Fatalf("end again: %d", r.StatusCode)
	}

	// an id the hub does not know (ended, or the hub restarted): the round runs in a new session, cold
	a = ask(t, base, alice, id)
	if a.code != 200 || !a.session.Renewed || a.session.ID == id || !validSessionID(a.session.ID) ||
		a.header.Get(privateSessionHeader) != a.session.ID || a.session.Cache != engine.SessionCold {
		t.Fatalf("an unknown session: %d %+v %s", a.code, a.session, a.body)
	}
	if b := ask(t, base, alice, a.session.ID); b.session.Renewed || b.session.Cache != engine.SessionWarm {
		t.Fatalf("the renewed session's next round: %+v", b.session)
	}

	// nothing of a session on disk (the hub's files, the workers')
	for _, dir := range []string{hubDir, macA.dir, macB.dir} {
		for _, s := range []string{id, workerID, moved, a.session.ID} {
			if hits := filesWith(t, dir, s); len(hits) > 0 {
				t.Fatalf("a session id is in %v", hits)
			}
		}
	}
}

// A session that rests longer than its idle time ends: on the hub and on its worker (the cache goes).
func TestPrivateSessionIdle(t *testing.T) {
	defer func(d time.Duration) { chatPoll = d }(chatPoll)
	chatPoll = 200 * time.Millisecond
	s, srv := newHub(t, t.TempDir())
	s.cfg.PrivateSessionIdle = 300 * time.Millisecond
	base := srv.URL
	device := signIn(t, base, "laptop")
	_, app := makeClient(t, base, device, "passcraft")
	_, w := enroll(t, base, device, "Mac")
	mac := startSessionMac(t, base, w)

	id, idle := openSession(t, base, app, "")
	if idle != 0 { // (300 ms: 0 whole seconds)
		t.Fatalf("idle %d", idle)
	}
	if a := ask(t, base, app, id); a.code != 200 || a.session.Cache != engine.SessionCold {
		t.Fatalf("round: %d %+v", a.code, a.session)
	}
	wid := mac.chat.lastID()
	waitFor(t, "the idle session ended on the hub and the worker", func() bool {
		mac.chat.mu.Lock()
		cached := mac.chat.caches[wid]
		mac.chat.mu.Unlock()
		return s.privSessions.count() == 0 && !mac.mgr.SessionOpen(wid) && !cached
	})
	if a := ask(t, base, app, id); !a.session.Renewed || a.session.Cache != engine.SessionCold {
		t.Fatalf("after the idle time: %+v", a.session)
	}
}
