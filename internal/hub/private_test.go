package hub

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/philipparndt/ai-connector/internal/engine"
	"github.com/philipparndt/ai-connector/internal/jobs"
	"github.com/philipparndt/ai-connector/internal/prompts"
	"github.com/philipparndt/ai-connector/internal/web"
)

// namedChat is fakeChat under another backend's name (the privacy rule goes by the backend, engine.Privacy).
type namedChat struct {
	*fakeChat
	name string
}

func (n namedChat) Name() string { return n.name }

type privateMac struct {
	mgr   *jobs.Manager
	dir   string
	local *fakeChat // the built-in chat engine's stand-in: takes private jobs
	other *fakeChat // Claude Code's and an unknown engine's: do not
}

// calls: how many jobs reached the backends.
func (m *privateMac) calls() int {
	n := 0
	for _, c := range []*fakeChat{m.local, m.other} {
		c.mu.Lock()
		n += len(c.got)
		c.mu.Unlock()
	}
	return n
}

// startPrivateMac connects a worker with a chat model that takes private jobs (local-chat), Claude Code and a chat
// model of an engine the privacy rule does not know (plain-chat). wrap changes its API (nil: as it is).
func startPrivateMac(t *testing.T, base, token string, wrap func(http.Handler) http.Handler) *privateMac {
	t.Helper()
	cat := &engine.Catalog{Models: []*engine.Model{
		{ID: "local-chat", Name: "Local", Kind: engine.Chat, Backend: "mlx-go", Size: gib, Here: true},
		{ID: "claude-code/sonnet", Name: "Claude", Kind: engine.Chat, Backend: engine.BackendClaudeCode, Here: true},
		{ID: "plain-chat", Name: "Plain", Kind: engine.Chat, Backend: "fakechat", Size: gib, Here: true},
	}}
	m := &privateMac{local: &fakeChat{}, other: &fakeChat{}, dir: t.TempDir()}
	m.mgr = jobs.New(cat, []engine.Backend{namedChat{m.local, "mlx-go"}, namedChat{m.other, engine.BackendClaudeCode}, m.other}, m.dir)
	api := withRAM((&web.Server{Jobs: m.mgr, Prompts: prompts.Open(m.dir), Version: "test"}).Handler(), 64)
	if wrap != nil {
		api = wrap(api)
	}
	stop, _ := connectWorkerWith(t, base, token, api)
	t.Cleanup(func() {
		stop()
		for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline) && !m.mgr.Settled(); time.Sleep(5 * time.Millisecond) {
		}
	})
	return m
}

// listen follows GET /api/events with a token and keeps everything it hears.
type listener struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func listen(t *testing.T, base, token string) *listener {
	t.Helper()
	req, err := http.NewRequest("GET", base+"/api/events", nil)
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+token)
	r, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Body.Close() })
	l := &listener{}
	hello := make(chan struct{})
	go func() {
		br := bufio.NewReader(r.Body)
		first := true
		for {
			line, err := br.ReadString('\n')
			if first {
				close(hello)
				first = false
			}
			if err != nil {
				return
			}
			l.mu.Lock()
			l.buf.WriteString(line)
			l.mu.Unlock()
		}
	}()
	select {
	case <-hello:
	case <-time.After(5 * time.Second):
		t.Fatal("the event stream did not open")
	}
	return l
}

func (l *listener) heard() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.buf.String()
}

// filesWith names the files under dir that contain s.
func filesWith(t *testing.T, dir, s string) []string {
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

type completion struct {
	ID      string
	Private bool
	Choices []struct {
		Message struct {
			Content   string
			ToolCalls []struct {
				Function struct{ Name, Arguments string }
			} `json:"tool_calls"`
		}
		Delta struct {
			Content string
		}
		FinishReason string `json:"finish_reason"`
	}
	Usage map[string]int
}

// A private chat completion: its answer in full to the caller (whole and streamed, with the confirmation), redacted
// in the job list and in the events of someone else, no trace in the worker's history or the hub's files, gone when
// it ended; advertised by /v1/models and the capabilities; refused where it cannot be honoured.
func TestPrivateChat(t *testing.T) {
	defer func(d time.Duration) { chatPoll = d }(chatPoll)
	chatPoll = 200 * time.Millisecond
	const marker, plain = "MARKER-4b1d-secret", "PLAIN-8e02-kept"
	hubDir := t.TempDir()
	_, srv := newHub(t, hubDir)
	base := srv.URL
	device := signIn(t, base, "laptop")
	_, token := makeClient(t, base, device, "passwords")
	_, wtok := enroll(t, base, device, "Mac")
	mac := startPrivateMac(t, base, wtok, nil)

	// advertised: which models take a private request, and where they run
	r := do(t, "GET", base+"/v1/models", token, nil)
	var models struct {
		Data []struct {
			ID       string
			Private  *bool
			Location string
		}
	}
	decode(t, r, &models)
	adv := map[string]string{}
	for _, m := range models.Data {
		if m.Private == nil {
			t.Fatalf("%s does not say whether it takes private requests", m.ID)
		}
		adv[m.ID] = m.Location
		if *m.Private {
			adv[m.ID] += " private"
		}
	}
	if adv["local-chat"] != "local private" || adv["claude-code/sonnet"] != "cloud" || adv["plain-chat"] != "local" {
		t.Fatalf("/v1/models: %v", adv)
	}
	r = do(t, "GET", base+"/api/capabilities", token, nil)
	var caps struct {
		Private bool
		Models  []struct {
			ID       string
			Private  bool
			Location string
		}
	}
	decode(t, r, &caps)
	if !caps.Private {
		t.Fatal("the capabilities do not say the server knows private jobs")
	}
	for _, m := range caps.Models {
		if m.Private != (m.ID == "local-chat") || (m.Location == "cloud") != (m.ID == "claude-code/sonnet") {
			t.Fatalf("capabilities: %+v", m)
		}
	}

	// someone else listens to everything (a device: it sees every job)
	ears := listen(t, base, device)

	// not streamed; while it runs, the job is in the lists redacted
	hold := make(chan struct{})
	mac.local.mu.Lock()
	mac.local.hold = hold
	mac.local.mu.Unlock()
	type answer struct {
		code   int
		header http.Header
		body   []byte
	}
	done := make(chan answer, 1)
	go func() {
		r := do(t, "POST", base+"/v1/chat/completions", token, strings.NewReader(`{"model":"local-chat","private":true,
			"messages":[{"role":"system","content":"notes `+marker+`"},{"role":"user","content":"say:`+marker+` is the password"}]}`))
		defer r.Body.Close()
		b, _ := io.ReadAll(r.Body)
		done <- answer{r.StatusCode, r.Header, b}
	}()
	waitFor(t, "the private job running", func() bool {
		js := mac.mgr.Jobs()
		return len(js) == 1 && js[0].State == jobs.Running
	})
	id := ""
	for _, tok := range []string{device, token} { // the device, and the client that submitted it
		r := do(t, "GET", base+"/api/jobs", tok, nil)
		b, _ := io.ReadAll(r.Body)
		r.Body.Close()
		var list []struct {
			ID      string
			Private bool
			State   string
			Request map[string]any
		}
		json.Unmarshal(b, &list)
		if len(list) != 1 || !list[0].Private || list[0].State != "running" || list[0].Request["client"] != "passwords" ||
			list[0].Request["messages"] != nil || strings.Contains(string(b), marker) {
			t.Fatalf("the job list while it runs: %s", b)
		}
		id = list[0].ID
	}
	for _, path := range []string{"/api/jobs/" + id, "/api/jobs/" + id + "/transcript?full=1"} {
		r := do(t, "GET", base+path, device, nil)
		b, _ := io.ReadAll(r.Body)
		r.Body.Close()
		if strings.Contains(string(b), marker) {
			t.Fatalf("%s tells the private content: %s", path, b)
		}
	}
	close(hold)
	mac.local.mu.Lock()
	mac.local.hold = nil
	mac.local.mu.Unlock()
	a := <-done
	var res completion
	json.Unmarshal(a.body, &res)
	if a.code != 200 || a.header.Get(privateHeader) != "1" || !res.Private || res.ID != id || len(res.Choices) != 1 ||
		res.Choices[0].Message.Content != marker+" is the password" || res.Usage["completion_tokens"] != 5 {
		t.Fatalf("the private completion: %d %v %s", a.code, a.header, a.body)
	}
	if got := mac.local.last(); !got.Private || got.Client != "passwords" || len(got.Messages) != 2 {
		t.Fatalf("the job the engine ran: %+v", got)
	}

	// streamed: the confirmation in the header and the first chunk, the whole answer in the deltas
	r = do(t, "POST", base+"/v1/chat/completions", token, strings.NewReader(`{"model":"local-chat","private":true,"stream":true,
		"messages":[{"role":"user","content":"say:streamed `+marker+` in pieces"}]}`))
	if r.StatusCode != 200 || r.Header.Get(privateHeader) != "1" {
		t.Fatalf("the private stream: %d %v", r.StatusCode, r.Header)
	}
	_, data := sse(t, r)
	if len(data) < 3 || data[len(data)-1] != "[DONE]" {
		t.Fatalf("stream %v", data)
	}
	var text strings.Builder
	for i, d := range data[:len(data)-1] {
		var c completion
		if err := json.Unmarshal([]byte(d), &c); err != nil || len(c.Choices) != 1 {
			t.Fatalf("chunk %s", d)
		}
		if c.Private != (i == 0) {
			t.Fatalf("chunk %d: private %v", i, c.Private)
		}
		text.WriteString(c.Choices[0].Delta.Content)
	}
	if text.String() != "streamed "+marker+" in pieces" {
		t.Fatalf("streamed text %q", text.String())
	}

	// with the caller's tools: the calls come back (from the job's result, which only its own stream carries)
	c, b := post(t, base+"/v1/chat/completions", token, `{"model":"local-chat","private":true,
		"tools":[{"type":"function","function":{"name":"lookup","description":"`+marker+`"}}],
		"messages":[{"role":"user","content":"hi"},{"role":"assistant","tool_calls":[{"id":"c0","function":{"name":"lookup","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"c0","content":"`+marker+`"}]}`)
	res = completion{}
	json.Unmarshal(b, &res)
	if c != 200 || len(res.Choices) != 1 || res.Choices[0].FinishReason != "tool_calls" || len(res.Choices[0].Message.ToolCalls) != 1 ||
		res.Choices[0].Message.ToolCalls[0].Function.Name != "lookup" {
		t.Fatalf("private tool calls: %d %s", c, b)
	}

	// the native API: the answer of the submission is the job's stream
	r = do(t, "POST", base+"/api/jobs", token, strings.NewReader(`{"model":"local-chat","private":true,
		"messages":[{"role":"user","content":"say:native `+marker+`"}]}`))
	if r.StatusCode != 200 || r.Header.Get(privateHeader) != "1" || !strings.HasPrefix(r.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("a private job of the native API: %d %v", r.StatusCode, r.Header)
	}
	_, data = sse(t, r)
	var last struct {
		Job struct {
			State, Text string
			Private     bool
			Request     map[string]any
		}
	}
	json.Unmarshal([]byte(data[len(data)-1]), &last)
	if last.Job.State != "done" || last.Job.Text != "native "+marker || !last.Job.Private || last.Job.Request["messages"] != nil {
		t.Fatalf("the native stream ends with %s", data[len(data)-1])
	}

	// a plain request beside them, kept and shown as ever
	c, b = post(t, base+"/v1/chat/completions", token, `{"model":"local-chat","messages":[{"role":"user","content":"say:`+plain+`"}]}`)
	if c != 200 || strings.Contains(string(b), `"private"`) {
		t.Fatalf("a plain completion: %d %s", c, b)
	}

	// nothing of the private ones is left: the lists, the worker's files, the hub's files, the other listener
	waitFor(t, "the worker settled", func() bool { return mac.mgr.Settled() })
	js := mac.mgr.Jobs()
	if len(js) != 1 || js[0].Private || js[0].Text != plain {
		t.Fatalf("the jobs left: %+v", js)
	}
	if hits := append(filesWith(t, mac.dir, marker), filesWith(t, hubDir, marker)...); len(hits) != 0 {
		t.Fatalf("the private content is on disk: %v", hits)
	}
	if hits := filesWith(t, mac.dir, plain); len(hits) != 1 || filepath.Base(hits[0]) != "history.json" {
		t.Fatalf("the plain job's history: %v", hits)
	}
	waitFor(t, "the listener heard the plain job", func() bool { return strings.Contains(ears.heard(), plain) })
	heard := ears.heard()
	if strings.Contains(heard, marker) {
		t.Fatal("someone else's event stream carried the private content")
	}
	if !strings.Contains(heard, `"jobId":"`+id+`"`) || !strings.Contains(heard, `"private":true`) {
		t.Fatalf("the listener did not hear of the private job (redacted): %s", heard)
	}

	// refused, not run as plain jobs
	before := mac.calls()
	for name, body := range map[string]string{
		"Claude Code":       `{"model":"claude-code/sonnet","private":true,"messages":[{"role":"user","content":"hi"}]}`,
		"an unknown engine": `{"model":"plain-chat","private":true,"messages":[{"role":"user","content":"hi"}]}`,
		"streamed":          `{"model":"claude-code/sonnet","private":true,"stream":true,"messages":[{"role":"user","content":"hi"}]}`,
		"images": `{"model":"local-chat","private":true,"messages":[{"role":"user","content":[{"type":"image_url",
			"image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}]}`,
	} {
		c, b := post(t, base+"/v1/chat/completions", token, body)
		if typ, code := openAIError(t, b); c != 400 || typ != "invalid_request_error" || code != "private_unsupported" {
			t.Errorf("%s: %d %s", name, c, b)
		}
	}
	if c, _ := post(t, base+"/v1/chat/completions", token, `{"model":"local-chat","private":"yes","messages":[{"role":"user","content":"hi"}]}`); c != 400 {
		t.Errorf("private as a text: %d", c)
	}
	for name, body := range map[string]string{
		"Claude Code":       `{"model":"claude-code/sonnet","private":true,"messages":[{"role":"user","content":"hi"}]}`,
		"an unknown engine": `{"model":"plain-chat","private":true,"messages":[{"role":"user","content":"hi"}]}`,
		"an unknown model":  `{"model":"nope","private":true,"messages":[{"role":"user","content":"hi"}]}`,
		"a zone":            `{"model":"local-chat","private":true,"zone":"web","messages":[{"role":"user","content":"hi"}]}`,
		"private as a text": `{"model":"local-chat","private":"yes","messages":[{"role":"user","content":"hi"}]}`,
	} {
		if c, _, _ := submitJob(t, base, token, body); c != 400 {
			t.Errorf("the native API, %s: %d", name, c)
		}
	}
	if c, _, e := submitJob(t, base, token, `{"model":"plain-chat","private":true,"messages":[{"role":"user","content":"hi"}]}`); c != 400 || e["error"] != "private-unsupported" {
		t.Errorf("the native API's refusal: %d %v", c, e)
	}
	if n := mac.calls(); n != before {
		t.Fatalf("%d refused requests reached an engine", n-before)
	}
}

// A worker that does not say it knows private jobs (an older one would keep the job like any other) gets none: the
// request is refused, nothing reaches the worker's queue. Plain requests go to it as before.
func TestPrivateNeedsACapableWorker(t *testing.T) {
	_, srv := newHub(t, t.TempDir())
	base := srv.URL
	device := signIn(t, base, "laptop")
	_, token := makeClient(t, base, device, "passwords")
	_, wtok := enroll(t, base, device, "Old Mac")
	submitted := 0
	var mu sync.Mutex
	mac := startPrivateMac(t, base, wtok, func(api http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == "POST" && r.URL.Path == "/api/jobs" {
				mu.Lock()
				submitted++
				mu.Unlock()
			}
			if r.URL.Path != "/api/info" {
				api.ServeHTTP(w, r)
				return
			}
			rec := &recorder{header: http.Header{}}
			api.ServeHTTP(rec, r)
			var info map[string]any
			json.Unmarshal(rec.body.Bytes(), &info)
			delete(info, "private") // as a worker from before private jobs answers
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(info)
		})
	})

	r := do(t, "GET", base+"/v1/models", token, nil)
	var models struct {
		Data []struct {
			ID      string
			Private bool
		}
	}
	decode(t, r, &models)
	for _, m := range models.Data {
		if m.Private {
			t.Fatalf("%s is advertised as private on a worker that does not know private jobs", m.ID)
		}
	}
	for _, stream := range []string{"false", "true"} {
		c, b := post(t, base+"/v1/chat/completions", token, `{"model":"local-chat","private":true,"stream":`+stream+`,
			"messages":[{"role":"user","content":"hi"}]}`)
		if typ, code := openAIError(t, b); c != 400 || typ != "invalid_request_error" || code != "private_unsupported" ||
			!strings.Contains(string(b), "update the worker") {
			t.Fatalf("stream %s: %d %s", stream, c, b)
		}
	}
	if c, _, e := submitJob(t, base, token, `{"model":"local-chat","private":true,"messages":[{"role":"user","content":"hi"}]}`); c != 400 || e["error"] != "private-unsupported" {
		t.Fatalf("the native API: %d %v", c, e)
	}
	mu.Lock()
	n := submitted
	mu.Unlock()
	if n != 0 || mac.calls() != 0 {
		t.Fatalf("%d submissions and %d jobs reached the worker", n, mac.calls())
	}
	// a plain request is taken as before
	if c, b := post(t, base+"/v1/chat/completions", token, `{"model":"local-chat","messages":[{"role":"user","content":"hi"}]}`); c != 200 {
		t.Fatalf("a plain completion: %d %s", c, b)
	}
}

// The private rule by itself: which workers a private job may go to, and why none.
func TestNarrowPrivate(t *testing.T) {
	model := func(private bool) []catalogModel {
		return []catalogModel{{ID: "m", Kind: "chat", Private: private}, {ID: "claude-code/sonnet", Kind: "chat", Backend: "claude-code", Private: true}}
	}
	old := &node{name: "old", known: true, routes: true, models: model(true)}                     // says nothing of private jobs
	cloud := &node{name: "cloud", known: true, routes: true, private: true, models: model(false)} // its "m" leaves the machine
	good := &node{name: "good", known: true, routes: true, private: true, models: model(true)}
	if able, e := narrowPrivate([]*node{old, cloud, good}, catalogModel{ID: "m"}); e != nil || len(able) != 1 || able[0] != good {
		t.Fatalf("able %v, %v", able, e)
	}
	if _, e := narrowPrivate([]*node{old}, catalogModel{ID: "m"}); e == nil || e.status != 400 || e.code != "private_unsupported" || !strings.Contains(e.message, "update") {
		t.Fatalf("an old worker only: %+v", e)
	}
	if _, e := narrowPrivate([]*node{old, cloud}, catalogModel{ID: "m"}); e == nil || e.status != 400 || strings.Contains(e.message, "update") {
		t.Fatalf("a model that does not take them: %+v", e)
	}
	if _, e := narrowPrivate([]*node{good}, catalogModel{ID: "claude-code/sonnet", Backend: "claude-code"}); e == nil || !strings.Contains(e.message, "Anthropic") {
		t.Fatalf("Claude Code, whatever a worker says: %+v", e)
	}
	for raw, want := range map[string]bool{``: false, `null`: false, `false`: false, `true`: true, `"yes"`: true, `1`: true, ` true `: true} {
		if isPrivate(json.RawMessage(raw)) != want {
			t.Errorf("isPrivate(%s) is not %v", raw, want)
		}
	}
}

// A private job whose caller goes away is canceled and gone: nobody else could read its answer. Through the OpenAI
// API and through the native one (the worker's stream itself).
func TestPrivateCanceledWhenCallerGoes(t *testing.T) {
	defer func(d time.Duration) { chatPoll = d }(chatPoll)
	chatPoll = 100 * time.Millisecond
	_, srv := newHub(t, t.TempDir())
	base := srv.URL
	device := signIn(t, base, "laptop")
	_, token := makeClient(t, base, device, "passwords")
	_, wtok := enroll(t, base, device, "Mac")
	mac := startPrivateMac(t, base, wtok, nil)
	hold := make(chan struct{})
	defer close(hold)
	mac.local.mu.Lock()
	mac.local.hold = hold
	mac.local.mu.Unlock()

	for _, c := range []struct{ path, body string }{
		{"/v1/chat/completions", `{"model":"local-chat","private":true,"stream":true,"messages":[{"role":"user","content":"hi"}]}`},
		{"/v1/chat/completions", `{"model":"local-chat","private":true,"messages":[{"role":"user","content":"hi"}]}`},
		{"/api/jobs", `{"model":"local-chat","private":true,"messages":[{"role":"user","content":"hi"}]}`},
	} {
		ctx, cancel := context.WithCancel(context.Background())
		req, _ := http.NewRequestWithContext(ctx, "POST", base+c.path, strings.NewReader(c.body))
		req.Header.Set("Authorization", "Bearer "+token)
		gone := make(chan struct{})
		go func() {
			defer close(gone)
			if r, err := http.DefaultClient.Do(req); err == nil {
				io.Copy(io.Discard, r.Body)
				r.Body.Close()
			}
		}()
		waitFor(t, "the private job running ("+c.path+")", func() bool {
			js := mac.mgr.Jobs()
			return len(js) == 1 && js[0].State == jobs.Running
		})
		cancel()
		<-gone
		waitFor(t, "the private job gone ("+c.path+")", func() bool { return len(mac.mgr.Jobs()) == 0 })
	}
}

// A single worker from before routes gets everything forwarded as it is — but not a private job.
func TestPrivateNotToAnOlderWorkerAlone(t *testing.T) {
	_, srv := newHub(t, t.TempDir())
	base := srv.URL
	device := signIn(t, base, "laptop")
	_, wtok := enroll(t, base, device, "Old Mac")
	mac := startPrivateMac(t, base, wtok, func(api http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/api/info" { // as an mlxlab from before routes answers
				w.Header().Set("Content-Type", "application/json")
				io.WriteString(w, `{"app":"mlxlab","specs":{},"state":{"running":null,"queued":0,"loaded":{}}}`)
				return
			}
			r.Header.Del(routeHeader)
			api.ServeHTTP(w, r)
		})
	})
	for _, private := range []string{`true`, `"yes"`} {
		c, _, e := submitJob(t, base, device, `{"model":"local-chat","private":`+private+`,"messages":[{"role":"user","content":"hi"}]}`)
		if c != 400 || e["error"] != "private-unsupported" {
			t.Fatalf("private %s: %d %v", private, c, e)
		}
	}
	if c, b := post(t, base+"/v1/chat/completions", device, `{"model":"local-chat","private":true,"messages":[{"role":"user","content":"hi"}]}`); c < 400 {
		t.Fatalf("a private completion: %d %s", c, b)
	}
	if mac.calls() != 0 {
		t.Fatal("a private job reached the older worker")
	}
	if c, j, _ := submitJob(t, base, device, `{"model":"local-chat","messages":[{"role":"user","content":"hi"}]}`); c != 200 || j.ID == "" {
		t.Fatalf("a plain job: %d", c)
	}
}
