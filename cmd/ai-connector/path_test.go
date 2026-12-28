package main

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// --install links the program into ~/.local/bin (once; a file there that is not a link stays) and says when that
// folder is not on the PATH.
func TestLinkIntoPath(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the installer puts the folder on the PATH there")
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("PATH", "/usr/bin")
	link := filepath.Join(home, ".local", "bin", "ai-connector")
	msg := linkIntoPath()
	exe, _ := os.Executable()
	exe, _ = filepath.EvalSymlinks(exe)
	if to, err := filepath.EvalSymlinks(link); err != nil || to != exe || !strings.Contains(msg, "linked") || !strings.Contains(msg, "not on your PATH") {
		t.Fatalf("link %q %v: %s", to, err, msg)
	}
	t.Setenv("PATH", "/usr/bin:"+filepath.Join(home, ".local", "bin"))
	if msg := linkIntoPath(); msg != "" {
		t.Fatalf("again: %q", msg)
	}
	os.Remove(link)
	os.WriteFile(link, []byte("#!/bin/sh\n"), 0o755)
	if msg := linkIntoPath(); !strings.Contains(msg, "another program") {
		t.Fatalf("a file of its own: %q", msg)
	}
	if b, _ := os.ReadFile(link); string(b) != "#!/bin/sh\n" {
		t.Fatal("the other program was replaced")
	}
}

func TestOnPath(t *testing.T) {
	if !onPath("/a/b", "/x:/a/b/:/y") || onPath("/a/b", "/x:/a/bc") {
		t.Fatal("onPath")
	}
}
