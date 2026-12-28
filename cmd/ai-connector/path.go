package main

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
)

// linkIntoPath puts this program on the PATH of new terminals, so that `ai-connector ui` works from any of them: a
// link ~/.local/bin/ai-connector to it (macOS, Linux — Claude Code's own folder; on Windows the installer adds the
// program's folder to the PATH). A file there that is not a link is left alone. It says what it did, or what is left
// to do ("" nothing to say).
func linkIntoPath() string {
	if runtime.GOOS == "windows" {
		return ""
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	if real, err := filepath.EvalSymlinks(exe); err == nil {
		exe = real
	}
	bin := filepath.Join(home, ".local", "bin")
	link := filepath.Join(bin, "ai-connector")
	msg := ""
	switch fi, err := os.Lstat(link); {
	case err == nil && fi.Mode()&os.ModeSymlink == 0:
		return link + " is another program: left alone (" + exe + " is this one)"
	case err == nil:
		if to, _ := filepath.EvalSymlinks(link); to == exe {
			break // there already
		}
		fallthrough
	default:
		if err := os.MkdirAll(bin, 0o755); err != nil {
			return ""
		}
		_ = os.Remove(link)
		if err := os.Symlink(exe, link); err != nil {
			return "could not link " + link + ": " + err.Error()
		}
		msg = "linked " + link + " → " + exe
	}
	if !onPath(bin, os.Getenv("PATH")) {
		if msg != "" {
			msg += "\n"
		}
		msg += bin + " is not on your PATH: add it to use `ai-connector ui` in a new terminal, e.g.\n" +
			`  echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc`
	}
	return msg
}

// onPath: dir is one of PATH's folders.
func onPath(dir, path string) bool {
	return slices.ContainsFunc(filepath.SplitList(path), func(p string) bool {
		return filepath.Clean(strings.TrimSpace(p)) == filepath.Clean(dir)
	})
}
