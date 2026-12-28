package hub

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"
)

// A program on this computer that knows the password gets a link that signs a browser in once and leads to the
// console; not with a wrong password, not through a proxy, not twice.
func TestLoginLink(t *testing.T) {
	_, srv := newHub(t, t.TempDir())
	base := srv.URL
	ask := func(body string, hdr map[string]string) (int, string) {
		req, _ := http.NewRequest("POST", base+"/api/login/link", strings.NewReader(body))
		for k, v := range hdr {
			req.Header.Set(k, v)
		}
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		var out struct{ URL string }
		json.NewDecoder(res.Body).Decode(&out)
		return res.StatusCode, out.URL
	}
	if c, _ := ask(`{"password":"wrong","user":"Ada"}`, nil); c != 401 {
		t.Fatalf("a wrong password: %d", c)
	}
	if c, _ := ask(`{"password":"`+password+`","user":"Ada"}`, map[string]string{"X-Forwarded-For": "10.0.0.7"}); c != 403 {
		t.Fatalf("through a proxy: %d", c)
	}
	c, link := ask(`{"password":"`+password+`","user":"Ada","device":"Mac (ai-connector ui)"}`, nil)
	if c != 200 || !strings.HasPrefix(link, "/login/") {
		t.Fatalf("the link: %d %q", c, link)
	}
	noRedirect := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	res, err := noRedirect.Get(base + link)
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	var session string
	for _, ck := range res.Cookies() {
		if ck.Name == CookieName {
			session = ck.Value
		}
	}
	if res.StatusCode != http.StatusSeeOther || res.Header.Get("Location") != "/console/" || session == "" {
		t.Fatalf("using it: %d %q (session %v)", res.StatusCode, res.Header.Get("Location"), session != "")
	}
	// the session is a device of Ada's
	if r := do(t, "GET", base+"/api/devices", session, nil); r.StatusCode != 200 {
		t.Fatalf("signed in: %d", r.StatusCode)
	}
	if res, _ := noRedirect.Get(base + link); res.StatusCode != http.StatusGone {
		t.Fatalf("used twice: %d", res.StatusCode)
	}
}

// Not through a proxy, whichever header names it.
func TestLoginLinkProxyHeaders(t *testing.T) {
	_, srv := newHub(t, t.TempDir())
	for _, h := range []string{"X-Forwarded-For", "X-Real-Ip", "Forwarded"} {
		req, _ := http.NewRequest("POST", srv.URL+"/api/login/link", strings.NewReader(`{"password":"`+password+`","user":"Ada"}`))
		req.Header.Set(h, "for=10.0.0.7")
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
		if res.StatusCode != http.StatusForbidden {
			t.Fatalf("%s: %d", h, res.StatusCode)
		}
	}
}

// A link older than loginLinkLife signs nobody in.
func TestLoginLinkExpires(t *testing.T) {
	s, srv := newHub(t, t.TempDir())
	res, err := http.Post(srv.URL+"/api/login/link", "application/json", strings.NewReader(`{"password":"`+password+`","user":"Ada"}`))
	if err != nil {
		t.Fatal(err)
	}
	var out struct{ URL string }
	json.NewDecoder(res.Body).Decode(&out)
	res.Body.Close()
	code := strings.TrimPrefix(out.URL, "/login/")
	s.loginLinks.mu.Lock()
	x, ok := s.loginLinks.m[code]
	x.expires = time.Now().Add(-time.Second)
	s.loginLinks.m[code] = x
	s.loginLinks.mu.Unlock()
	if !ok {
		t.Fatalf("no link %q", out.URL)
	}
	noRedirect := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	res, err = noRedirect.Get(srv.URL + out.URL)
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	if res.StatusCode != http.StatusGone || len(res.Cookies()) != 0 {
		t.Fatalf("an expired link: %d %v", res.StatusCode, res.Cookies())
	}
}

// Guessing the password is rate-limited as /api/login: after 10 tries a minute even the right one waits.
func TestLoginLinkRateLimit(t *testing.T) {
	_, srv := newHub(t, t.TempDir())
	post := func(pw string) int {
		res, err := http.Post(srv.URL+"/api/login/link", "application/json", strings.NewReader(`{"password":"`+pw+`","user":"Ada"}`))
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
		return res.StatusCode
	}
	for i := range 10 {
		if c := post("wrong"); c != http.StatusUnauthorized {
			t.Fatalf("try %d: %d", i, c)
		}
	}
	if c := post(password); c != http.StatusTooManyRequests {
		t.Fatalf("the 11th: %d", c)
	}
}
