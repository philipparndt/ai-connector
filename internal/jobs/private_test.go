package jobs

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/philipparndt/ai-connector/internal/engine"
	"github.com/philipparndt/ai-connector/internal/llm"
)

// echo is a chat backend that puts the conversation's last message into everything a job can carry: a status, a
// log, a tool event, the text and the result. With hold it waits (for hold, or its cancel) first.
type echo struct {
	name string
	hold chan struct{}
}

func (e *echo) Name() string   { return e.name }
func (e *echo) Heavy() bool    { return false }
func (e *echo) Loaded() string { return "" }
func (e *echo) Unload()        {}
func (e *echo) Run(ctx context.Context, _ *engine.Model, r engine.Request, _ string, emit engine.Emit) error {
	if e.hold != nil {
		select {
		case <-e.hold:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	said := r.Messages[len(r.Messages)-1].Content
	emit.Status("answering " + said)
	emit.Log("log " + said)
	emit(engine.Event{Type: "tool", Data: map[string]any{"id": "t1", "name": "lookup", "arguments": said}})
	emit(engine.Event{Type: "text", Text: "you said: "})
	emit(engine.Event{Type: "text", Text: said})
	emit(engine.Event{Type: "stats", Data: map[string]any{"promptTokens": 7, "tokens": 5, "note": said}})
	emit(engine.Event{Type: "result", Data: map[string]any{"toolCalls": []map[string]any{{"id": "c1", "name": "f", "arguments": said}}}})
	if strings.HasPrefix(said, "fail") {
		return errors.New("failed on " + said)
	}
	return nil
}

// The models of the private tests: a built-in chat model (takes private jobs), Claude Code and an image model (do
// not), and a chat model of a backend the privacy rule does not know (does not).
func privateSetup(t *testing.T, dir string, e *echo) *Manager {
	t.Helper()
	cat := &engine.Catalog{Models: []*engine.Model{
		{ID: "local-chat", Kind: engine.Chat, Backend: "mlx-go", Images: true},
		{ID: "claude-code/sonnet", Kind: engine.Chat, Backend: engine.BackendClaudeCode},
		{ID: "other-chat", Kind: engine.Chat, Backend: "other"},
		{ID: "img", Kind: engine.Image, Backend: "mlx-go"},
	}}
	m := New(cat, []engine.Backend{e, &echo{name: engine.BackendClaudeCode}, &echo{name: "other"}}, dir)
	settle(t, m)
	return m
}

func chatOf(said string) []llm.Message {
	return []llm.Message{{Role: "system", Content: "sys " + said}, {Role: "user", Content: said}}
}

// follow takes a private job's feed to its end.
func follow(t *testing.T, f *Follow) []Update {
	t.Helper()
	var all []Update
	deadline := time.After(5 * time.Second)
	for {
		select {
		case <-f.Ready():
			us, ended := f.Take()
			all = append(all, us...)
			if ended {
				return all
			}
		case <-deadline:
			t.Fatal("the private job's feed did not end")
		}
	}
}

func settled(t *testing.T, m *Manager) {
	t.Helper()
	for deadline := time.Now().Add(3 * time.Second); !m.Settled(); time.Sleep(5 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the manager did not settle")
		}
	}
}

// A private job: in full to its caller, redacted to every other subscriber, never in history.json, gone from memory
// when it ends and after a restart. A plain job beside it is kept as before.
func TestPrivateJob(t *testing.T) {
	const marker, plain = "MARKER-7f3a-secret", "PLAIN-51c2-kept"
	dir := t.TempDir()
	m := privateSetup(t, dir, &echo{name: "mlx-go"})
	other, stop := m.Subscribe()
	defer stop()

	j, feed, err := m.SubmitPrivate(engine.Request{Model: "local-chat", Messages: chatOf(marker), Title: marker, Folder: marker,
		Tools: []llm.Tool{{Name: "f", Description: marker}}})
	if err != nil {
		t.Fatal(err)
	}
	if !j.Private || !j.Request.Private || j.Request.Title != "" || j.Request.Folder != "" {
		t.Fatalf("the job as submitted: %+v", j)
	}

	// its caller: every event, and at the end the job with the whole answer
	mine := follow(t, feed)
	var text string
	var last *Job
	kinds := map[string]bool{}
	for _, u := range mine {
		if u.Event != nil {
			kinds[u.Event.Type] = true
			if u.Event.Type == "text" {
				text += u.Event.Text
			}
		}
		if u.Job != nil {
			last = u.Job
		}
	}
	if text != "you said: "+marker || !kinds["status"] || !kinds["log"] || !kinds["tool"] || !kinds["stats"] || !kinds["result"] {
		t.Fatalf("the caller's feed: text %q, events %v", text, kinds)
	}
	if last == nil || last.State != Done || last.Text != text || !last.Private || len(last.Logs) != 1 || len(last.Tools) != 1 ||
		last.Result["toolCalls"] == nil || len(last.Request.Messages) != 0 {
		t.Fatalf("the caller's last job: %+v", last)
	}

	// a plain job beside it, kept as ever
	p, err := m.Submit(engine.Request{Model: "local-chat", Messages: chatOf(plain)})
	if err != nil {
		t.Fatal(err)
	}
	if done := wait(t, m, p.ID); done.State != Done || done.Text != "you said: "+plain || done.Private {
		t.Fatalf("the plain job: %+v", done)
	}
	settled(t, m)

	// everyone else: a redacted job (who, what model, its state, token counts), none of its events, then gone
	var heard []Update
	for len(other) > 0 {
		heard = append(heard, <-other)
	}
	b, _ := json.Marshal(heard)
	if strings.Contains(string(b), marker) {
		t.Fatalf("another subscriber heard the private content: %s", b)
	}
	states, gone, tokens := map[State]bool{}, false, false
	for _, u := range heard {
		if u.JobID != j.ID {
			continue
		}
		switch {
		case u.Event != nil:
			t.Fatalf("another subscriber got a private job's event: %+v", u.Event)
		case u.Job == nil:
			gone = true
		default:
			if !u.Job.Private || !u.Job.Request.Private || u.Job.Model != "local-chat" || u.Job.Text != "" || len(u.Job.Request.Messages) != 0 ||
				u.Job.Logs != nil || u.Job.Tools != nil || u.Job.Result != nil || u.Job.Status != string(u.Job.State) {
				t.Fatalf("not redacted: %+v", u.Job)
			}
			states[u.Job.State] = true
			if u.Job.State == Done {
				tokens = u.Job.Stats["tokens"] == 5 && u.Job.Stats["promptTokens"] == 7 && len(u.Job.Stats) == 2
			}
		}
	}
	if !states[Queued] || !states[Running] || !states[Done] || !gone || !tokens {
		t.Fatalf("the redacted job's life: states %v, gone %v, token counts %v", states, gone, tokens)
	}
	if !strings.Contains(string(b), plain) {
		t.Fatal("the plain job's content did not reach the subscriber")
	}

	// nothing of it is left: not in the lists, not in memory, not on disk
	if _, ok := m.Job(j.ID); ok {
		t.Fatal("the private job is still there")
	}
	for _, x := range m.Jobs() {
		if x.ID == j.ID {
			t.Fatal("the private job is still listed")
		}
	}
	m.mu.Lock()
	left, feeds := len(m.jobs), len(m.follows)
	m.mu.Unlock()
	if left != 1 || feeds != 0 {
		t.Fatalf("%d jobs and %d feeds in memory (the plain job only)", left, feeds)
	}
	if err := m.Cancel(j.ID); err == nil {
		t.Fatal("a private job that ended can still be canceled")
	}
	hist := noTrace(t, dir, marker, j.ID)
	if !strings.Contains(hist, plain) || !strings.Contains(hist, p.ID) {
		t.Fatal("the plain job is not in the history")
	}

	// and after a restart
	m2 := privateSetup(t, dir, &echo{name: "mlx-go"})
	js := m2.Jobs()
	if len(js) != 1 || js[0].ID != p.ID || js[0].Text != "you said: "+plain {
		t.Fatalf("after the restart: %+v", js)
	}
	noTrace(t, dir, marker, j.ID)
}

// noTrace reads every file under dir and fails when one names the marker or the job; it returns history.json.
func noTrace(t *testing.T, dir, marker, id string) string {
	t.Helper()
	hist := ""
	err := filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		if strings.Contains(string(b), marker) || strings.Contains(string(b), `"`+id+`"`) {
			t.Fatalf("%s has a trace of the private job", p)
		}
		if filepath.Base(p) == "history.json" {
			hist = string(b)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return hist
}

// While it waits and runs, a private job is in the lists redacted; it cannot be read, marked or continued; a failure
// tells others no reason; a canceled one (queued or running) is gone at once.
func TestPrivateJobWhileItRuns(t *testing.T) {
	const marker = "MARKER-running-9d1e"
	dir := t.TempDir()
	e := &echo{name: "mlx-go", hold: make(chan struct{})}
	m := privateSetup(t, dir, e)

	run, feedRun, err := m.SubmitPrivate(engine.Request{Model: "local-chat", Messages: chatOf(marker)})
	if err != nil {
		t.Fatal(err)
	}
	queued, feedQueued, err := m.SubmitPrivate(engine.Request{Model: "local-chat", Messages: chatOf(marker)})
	if err != nil {
		t.Fatal(err)
	}
	for deadline := time.Now().Add(3 * time.Second); ; time.Sleep(5 * time.Millisecond) {
		if j, _ := m.Job(run.ID); j != nil && j.State == Running {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the job does not run")
		}
	}
	js := m.Jobs()
	b, _ := json.Marshal(js)
	if len(js) != 2 || strings.Contains(string(b), marker) || !js[0].Private || js[0].State != Running || js[1].State != Queued {
		t.Fatalf("the list while it runs: %s", b)
	}
	one, _ := m.Job(queued.ID)
	b, _ = json.Marshal(one)
	if strings.Contains(string(b), marker) || one.Ahead == nil || *one.Ahead != 1 {
		t.Fatalf("the queued job: %s", b)
	}
	if _, err := m.Transcript(run.ID, TranscriptOptions{Full: true}); err == nil {
		t.Fatal("a private chat has a transcript")
	}
	if _, err := m.Star(run.ID, true); err == nil {
		t.Fatal("a private job can be starred")
	}
	if _, err := m.Rename(run.ID, "x"); err == nil {
		t.Fatal("a private job can be renamed")
	}
	if _, err := m.Move(run.ID, "x"); err == nil {
		t.Fatal("a private job can be moved")
	}
	if _, err := m.Retry(run.ID); err == nil {
		t.Fatal("a private job can be retried")
	}
	if _, err := m.Submit(engine.Request{Model: "local-chat", Parent: run.ID, Zone: "web", Messages: chatOf("more")}); err == nil {
		t.Fatal("a private job can be continued")
	}
	noTrace(t, dir, marker, run.ID)

	// canceled while queued: gone at once, its caller told
	if err := m.Cancel(queued.ID); err != nil {
		t.Fatal(err)
	}
	us := follow(t, feedQueued)
	if last := us[len(us)-1]; last.Job == nil || last.Job.State != Canceled {
		t.Fatalf("the canceled job's feed ends with %+v", last)
	}
	if _, ok := m.Job(queued.ID); ok {
		t.Fatal("the canceled private job is still there")
	}
	// canceled while running
	if err := m.Cancel(run.ID); err != nil {
		t.Fatal(err)
	}
	us = follow(t, feedRun)
	if last := us[len(us)-1]; last.Job == nil || last.Job.State != Canceled {
		t.Fatalf("the canceled job's feed ends with %+v", last)
	}
	settled(t, m)
	if len(m.Jobs()) != 0 {
		t.Fatalf("still listed: %+v", m.Jobs())
	}

	// a failure: the reason to the caller only
	close(e.hold)
	other, stop := m.Subscribe()
	defer stop()
	_, feed, err := m.SubmitPrivate(engine.Request{Model: "local-chat", Messages: chatOf("fail " + marker)})
	if err != nil {
		t.Fatal(err)
	}
	us = follow(t, feed)
	if last := us[len(us)-1].Job; last == nil || last.State != Failed || !strings.Contains(last.Error, marker) {
		t.Fatalf("the failed job as its caller sees it: %+v", last)
	}
	settled(t, m)
	failed := false
	for len(other) > 0 {
		u := <-other
		b, _ := json.Marshal(u)
		if strings.Contains(string(b), marker) {
			t.Fatalf("the failure told others its reason: %s", b)
		}
		failed = failed || u.Job != nil && u.Job.State == Failed && u.Job.Error != "" && u.Job.Problem == nil
	}
	if !failed {
		t.Fatal("the others did not hear that it failed")
	}
	noTrace(t, dir, marker, run.ID)
}

// What cannot be kept private is refused, not run as a plain job.
func TestPrivateRefused(t *testing.T) {
	m := privateSetup(t, t.TempDir(), &echo{name: "mlx-go"})
	msgs := chatOf("hi")
	png := llm.Image{ID: "image-1", MIME: "image/png", Data: []byte("\x89PNG\r\n\x1a\n")}
	for name, r := range map[string]engine.Request{
		"Claude Code":       {Model: "claude-code/sonnet", Messages: msgs},
		"an unknown engine": {Model: "other-chat", Messages: msgs},
		"another kind":      {Model: "img", Prompt: "a cat"},
		"a zone":            {Model: "local-chat", Messages: msgs, Zone: "web"},
		"a follow-up":       {Model: "local-chat", Messages: msgs, Parent: "1-1"},
		"images":            {Model: "local-chat", Messages: []llm.Message{{Role: "user", Content: "[image-1]", Images: []llm.Image{png}}}},
		"no messages":       {Model: "local-chat"},
	} {
		if _, _, err := m.SubmitPrivate(r); err == nil {
			t.Errorf("%s: taken as a private job", name)
		}
	}
	// Submit never takes one: nobody would follow it
	if _, err := m.Submit(engine.Request{Model: "local-chat", Messages: msgs, Private: true}); !errors.Is(err, ErrPrivate) {
		t.Fatalf("Submit took a private job: %v", err)
	}
	if n := len(m.Jobs()); n != 0 {
		t.Fatalf("%d jobs were made", n)
	}
}

// The history is its user's only: written 0600 in a directory made 0700, and a file from before is tightened at
// the start.
func TestHistoryModes(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("no file modes")
	}
	dir := filepath.Join(t.TempDir(), "config")
	m := privateSetup(t, dir, &echo{name: "mlx-go"})
	j, err := m.Submit(engine.Request{Model: "local-chat", Messages: chatOf("hi")})
	if err != nil {
		t.Fatal(err)
	}
	wait(t, m, j.ID)
	settled(t, m)
	mode := func(p string) os.FileMode {
		st, err := os.Stat(p)
		if err != nil {
			t.Fatal(err)
		}
		return st.Mode().Perm()
	}
	hist := filepath.Join(dir, "history.json")
	if mode(dir) != 0o700 || mode(hist) != 0o600 {
		t.Fatalf("modes: the directory %o, history.json %o", mode(dir), mode(hist))
	}

	// a history and a leftover temporary file from before
	if err := os.Chmod(hist, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(hist+".tmp", []byte("[]"), 0o644); err != nil {
		t.Fatal(err)
	}
	m2 := privateSetup(t, dir, &echo{name: "mlx-go"})
	if mode(hist) != 0o600 {
		t.Fatalf("history.json was not tightened at the start: %o", mode(hist))
	}
	if len(m2.Jobs()) != 1 {
		t.Fatal("the history was not read")
	}
	j2, err := m2.Submit(engine.Request{Model: "local-chat", Messages: chatOf("again")})
	if err != nil {
		t.Fatal(err)
	}
	wait(t, m2, j2.ID)
	settled(t, m2)
	if mode(hist) != 0o600 {
		t.Fatalf("history.json after a save: %o", mode(hist))
	}
	if _, err := os.Stat(hist + ".tmp"); err == nil {
		t.Fatal("the temporary file is left")
	}
}
