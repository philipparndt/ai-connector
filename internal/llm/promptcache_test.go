package llm

import (
	"go/parser"
	"go/token"
	"slices"
	"strings"
	"testing"
)

// The private sessions' caches: each its own, the least recently used dropped beyond the limit, every state handed
// back to be freed exactly once (replaced, evicted, dropped, all dropped).
func TestPromptCaches(t *testing.T) {
	var p promptCaches[string]
	if _, _, ok := p.get("a"); ok || p.has("a") {
		t.Fatal("an empty store has a cache")
	}
	if f := p.put("a", []int{1, 2}, "A1", 2); len(f) != 0 {
		t.Fatalf("freed %v", f)
	}
	if f := p.put("a", []int{1, 2, 3}, "A2", 2); !slices.Equal(f, []string{"A1"}) {
		t.Fatalf("the replaced state: %v", f)
	}
	p.put("b", []int{9}, "B", 2)
	// a is used: b is now the oldest, and goes when c comes
	if prompt, st, ok := p.get("a"); !ok || st != "A2" || !slices.Equal(prompt, []int{1, 2, 3}) {
		t.Fatalf("a: %v %v %v", prompt, st, ok)
	}
	if f := p.put("c", []int{5}, "C", 2); !slices.Equal(f, []string{"B"}) {
		t.Fatalf("evicted %v, want B", f)
	}
	if p.has("b") || !p.has("a") || !p.has("c") || p.len() != 2 {
		t.Fatal("the wrong cache was evicted")
	}
	// another session's key never finds this one's
	if _, _, ok := p.get(SessionCache("x")); ok {
		t.Fatal("a session found another's cache")
	}
	if st, ok := p.dropOldest("c"); !ok || st != "A2" {
		t.Fatalf("dropOldest: %v %v", st, ok)
	}
	if _, ok := p.dropOldest("c"); ok {
		t.Fatal("dropOldest dropped the one it was to keep")
	}
	if st, ok := p.drop("c"); !ok || st != "C" || p.has("c") {
		t.Fatalf("drop: %v %v", st, ok)
	}
	if _, ok := p.drop("c"); ok {
		t.Fatal("dropped twice")
	}
	p.put("d", nil, "D", 4)
	p.put("e", nil, "E", 4)
	f := p.dropAll()
	slices.Sort(f)
	if !slices.Equal(f, []string{"D", "E"}) || p.len() != 0 {
		t.Fatalf("dropAll: %v", f)
	}
	// a limit below one still keeps the one just put
	p.put("f", nil, "F", 0)
	if !p.has("f") {
		t.Fatal("a limit of 0 dropped the cache just put")
	}
	if SessionCache("a") == CacheShared || SessionCache("a") == CacheNone {
		t.Fatal("a session's key is a special key")
	}
}

// The sessions' caches are memory only: the file that keeps them imports nothing that writes, logs or sends.
func TestPromptCachesMemoryOnly(t *testing.T) {
	f, err := parser.ParseFile(token.NewFileSet(), "promptcache.go", nil, parser.ImportsOnly)
	if err != nil {
		t.Fatal(err)
	}
	for _, im := range f.Imports {
		if p := strings.Trim(im.Path.Value, `"`); p != "sync" {
			t.Fatalf("promptcache.go imports %s", p)
		}
	}
}
