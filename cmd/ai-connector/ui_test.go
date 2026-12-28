package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// signInLink: the whole URL from the hub's answer, and what each refusal means.
func TestSignInLink(t *testing.T) {
	var got map[string]string
	answer := func(status int, body string) *httptest.Server {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != "POST" || r.URL.Path != "/api/login/link" {
				http.NotFound(w, r)
				return
			}
			got = nil
			json.NewDecoder(r.Body).Decode(&got)
			w.WriteHeader(status)
			w.Write([]byte(body))
		}))
		t.Cleanup(ts.Close)
		return ts
	}

	ts := answer(200, `{"url":"/login/abc"}`)
	link, err := signInLink(ts.URL, "pw", "Mac (ai-connector ui)")
	if err != nil || link != ts.URL+"/login/abc" {
		t.Fatalf("ok: %q %v", link, err)
	}
	if got["password"] != "pw" || got["device"] != "Mac (ai-connector ui)" {
		t.Fatalf("asked with %v", got)
	}

	for name, c := range map[string]struct {
		status int
		body   string
		want   string
	}{
		"no such route":          {404, `404 page not found`, "older than `ai-connector ui`"},
		"older hub's auth":       {401, `{"error":"signin"}`, "older than `ai-connector ui`"},
		"a wrong password":       {401, `{"error":"password","message":"Wrong password"}`, "401 Unauthorized Wrong password"},
		"not from this computer": {403, `{"error":"local","message":"only here"}`, "403 Forbidden only here"},
		"no url":                 {200, `{}`, "a sign-in link"},
	} {
		ts := answer(c.status, c.body)
		if _, err := signInLink(ts.URL, "pw", "d"); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", name, err)
		}
	}

	if _, err := signInLink("http://127.0.0.1:1", "pw", "d"); err == nil || !strings.Contains(err.Error(), "ai-connector local at") {
		t.Errorf("nothing listening: %v", err)
	}
}
