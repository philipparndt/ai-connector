package main

// ai-connector ui: the console of this computer's `ai-connector local`, opened in the browser and signed in. Its
// address changes with every start (a free port on 127.0.0.1) and its password is in a file: this finds both (the
// discovery file, <files>/local/console-password) and asks the hub for a sign-in link (POST /api/login/link, only
// from this computer), so nobody types the password.

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/philipparndt/ai-connector/internal/engine"
	"github.com/philipparndt/ai-connector/internal/web"
)

const uiUsage = `ai-connector ui — open the console of this computer's ai-connector local, signed in

usage:
  ai-connector ui [--print]

  --print   print the sign-in link (valid for a minute, once) instead of opening the browser

It finds the running ai-connector local (its address changes with every start), signs the browser in without the
password and opens <address>/console/. The password, for signing in by hand: <files>/local/console-password.
`

func uiCommand(args []string) error {
	if helpFlag(args) {
		fmt.Print(uiUsage)
		return nil
	}
	fs := flag.NewFlagSet("ai-connector ui", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	printOnly := fs.Bool("print", false, "print the link")
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w (ai-connector ui --help)", err)
	}
	root := engine.ConfigDir()
	dir := filepath.Join(root, "local")
	base, err := runningLocal(root, dir)
	if err != nil {
		return err
	}
	pw, err := os.ReadFile(filepath.Join(dir, "console-password"))
	if err != nil {
		return fmt.Errorf("its console password: %w", err)
	}
	link, err := signInLink(base, strings.TrimSpace(string(pw)), web.HostName()+" (ai-connector ui)")
	if err != nil {
		return err
	}
	fmt.Printf("ai-connector local: %s (console %s/console/)\n", base, base)
	if *printOnly {
		fmt.Println(link)
		return nil
	}
	if err := openBrowser(link); err != nil {
		fmt.Printf("open this in a browser (valid for a minute, once): %s\n", link)
		return nil
	}
	fmt.Println("opened in the browser, signed in")
	return nil
}

// runningLocal is the address of the ai-connector local that runs with the settings in dir (its discovery file names
// it, and its process holds the instance lock).
func runningLocal(root, dir string) (string, error) {
	pid, held := lockHolder(instanceLock(dir))
	info, err := readLocalAI(root)
	if !held || pid <= 0 || err != nil || info.PID != pid || info.URL == "" {
		return "", errors.New("ai-connector local does not run on this computer: `ai-connector local --install` starts it " +
			"at login (its log: " + localLog() + ")")
	}
	return strings.TrimRight(info.URL, "/"), nil
}

// localLog is where the start at login of ai-connector local writes its log (install.go).
func localLog() string {
	switch runtime.GOOS {
	case "darwin":
		home, _ := os.UserHomeDir()
		return filepath.Join(home, "Library", "Logs", "ai-connector-local.log")
	case "linux":
		return "journalctl --user -u ai-connector-local"
	}
	return "the scheduled task \"ai-connector local\""
}

// signInLink asks the hub at base for a sign-in link with the password: the whole URL.
func signInLink(base, password, device string) (string, error) {
	body, _ := json.Marshal(map[string]string{"password": password, "device": device})
	c := &http.Client{Timeout: 10 * time.Second}
	res, err := c.Post(base+"/api/login/link", "application/json", bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("ai-connector local at %s: %w", base, err)
	}
	defer res.Body.Close()
	var out struct {
		URL     string `json:"url"`
		Error   string `json:"error"`
		Message string `json:"message"`
	}
	_ = json.NewDecoder(io.LimitReader(res.Body, 1<<16)).Decode(&out)
	// an older hub has no such route: its auth answers an unknown /api path with 401 {"error":"signin"} (a wrong
	// password here is {"error":"password"})
	if res.StatusCode == http.StatusNotFound || (res.StatusCode == http.StatusUnauthorized && out.Error == "signin") {
		return "", errors.New("the ai-connector local that runs is older than `ai-connector ui`: update it and start it again " +
			"(or sign in at " + base + "/console/ with the password in its console-password file)")
	}
	if res.StatusCode != http.StatusOK || out.URL == "" {
		return "", fmt.Errorf("a sign-in link: %s %s", res.Status, out.Message)
	}
	return base + out.URL, nil
}

// openBrowser opens u in the default browser.
func openBrowser(u string) error {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "darwin":
		cmd = exec.Command("open", u)
	case "windows":
		cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", u)
	default:
		cmd = exec.Command("xdg-open", u)
	}
	return cmd.Start()
}
