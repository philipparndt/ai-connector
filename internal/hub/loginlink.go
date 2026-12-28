package hub

import (
	"crypto/subtle"
	"encoding/json"
	"log"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"
)

// A sign-in link (`ai-connector ui`): a program on this computer that knows the password asks for a link that signs a
// browser in once — so the console opens signed in, nobody types the password. Only from this computer (the peer a
// loopback address, no proxy in between), at most loginLinkLife old, used once.
//
//	POST /api/login/link {"password", "device"?, "user"?}  → {"url":"/login/<code>"}  (403 not from this computer)
//	GET  /login/<code>                                     → signed in (the session cookie), on to /console/

const loginLinkLife = time.Minute

type loginLinks struct {
	mu sync.Mutex
	m  map[string]loginLink
}

type loginLink struct {
	device, user string
	expires      time.Time
}

func (l *loginLinks) add(device, user string) string {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.m == nil {
		l.m = map[string]loginLink{}
	}
	now := time.Now()
	for c, x := range l.m {
		if now.After(x.expires) {
			delete(l.m, c)
		}
	}
	code := randomString(32)
	l.m[code] = loginLink{device, user, now.Add(loginLinkLife)}
	return code
}

// use takes a link out (false: unknown, used or expired).
func (l *loginLinks) use(code string) (loginLink, bool) {
	l.mu.Lock()
	defer l.mu.Unlock()
	x, ok := l.m[code]
	delete(l.m, code)
	return x, ok && time.Now().Before(x.expires)
}

// fromThisComputer: the request comes straight from this computer (a loopback peer, not through a proxy — a proxy's
// headers could name anyone, and a proxy on this computer would make every peer loopback).
func fromThisComputer(r *http.Request) bool {
	if r.Header.Get("X-Forwarded-For") != "" || r.Header.Get("X-Real-Ip") != "" || r.Header.Get("Forwarded") != "" {
		return false
	}
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	ip := net.ParseIP(host)
	return err == nil && ip != nil && ip.IsLoopback()
}

func (s *Server) loginLink(w http.ResponseWriter, r *http.Request) {
	if !fromThisComputer(r) {
		writeJSON(w, http.StatusForbidden, map[string]string{"error": "local", "message": "A sign-in link is made only for a program on this computer"})
		return
	}
	if !s.logins.allow(clientIP(r)) {
		writeJSON(w, http.StatusTooManyRequests, map[string]string{"error": "rate", "message": "Too many attempts, try again in a minute"})
		return
	}
	var body struct {
		Password string `json:"password"`
		Device   string `json:"device"`
		User     string `json:"user"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<10)).Decode(&body); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "bad request", "message": err.Error()})
		return
	}
	if subtle.ConstantTimeCompare([]byte(body.Password), []byte(s.cfg.Password)) != 1 {
		time.Sleep(s.failDelay)
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "password", "message": "Wrong password"})
		return
	}
	user := cleanUser(body.User)
	if s.cfg.Owner != "" {
		user = s.cfg.Owner
	}
	if user == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "user", "message": "Who uses this device? A user name is needed"})
		return
	}
	device := strings.TrimSpace(body.Device)
	if device == "" {
		device = "Browser"
	}
	if len(device) > 100 {
		device = device[:100]
	}
	writeJSON(w, http.StatusOK, map[string]string{"url": "/login/" + s.loginLinks.add(device, user)})
}

func (s *Server) useLoginLink(w http.ResponseWriter, r *http.Request) {
	x, ok := s.loginLinks.use(r.PathValue("code"))
	if !ok {
		http.Error(w, "This sign-in link is used or expired: run `ai-connector ui` again.", http.StatusGone)
		return
	}
	token, dev, err := s.devices.add(x.device, x.user, "")
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	log.Printf("signed in: %q of %q (%s) with a sign-in link from this computer", dev.Name, dev.User, dev.ID)
	setSession(w, r, token, 365*24*60*60)
	w.Header().Set("Cache-Control", "no-store")
	http.Redirect(w, r, "/console/", http.StatusSeeOther)
}
