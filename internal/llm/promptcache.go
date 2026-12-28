package llm

import "sync"

// Which prompt cache a generation reads and keeps its state in (Options.Cache):
//
//   - CacheShared (""): the one shared cache of every non-private chat — the state after the last prompt, which the
//     next round of the same conversation continues;
//   - CacheNone: none — nothing is read, nothing is kept (a private chat without a session);
//   - SessionCache(id): a private session's own cache (docs/api.md "Private sessions"). It is held in memory only
//     (MLX arrays in the GPU's unified memory, never a file), never read by another session or by a non-private
//     chat, and dropped when the session ends (Engine.ForgetCache), when the model is unloaded (Engine.Close) or to
//     make room (MaxSessionCaches, memory pressure).
const (
	CacheShared = ""
	CacheNone   = "-"
)

// SessionCache is the cache key of a private session.
func SessionCache(id string) string { return "session:" + id }

// MaxSessionCaches bounds the private sessions' caches a loaded model keeps at once: a new one drops the one used
// least recently. A cache is the model's whole state after a conversation's prompt (with long tool results some
// hundred MB), so a few are kept, not one per client.
var MaxSessionCaches = 4

// promptCaches are the private sessions' prompt caches of a loaded model, least recently used dropped first. The
// states (C: the engine's cache) are freed by the caller — on the engine's thread — when put and drop hand them
// back. Safe for use from several goroutines (has is asked outside the engine's thread).
type promptCaches[C any] struct {
	mu   sync.Mutex
	m    map[string]*promptEntry[C]
	tick uint64
}

type promptEntry[C any] struct {
	prompt []int // the tokens of the prompt the state is after
	state  C
	used   uint64
}

// get is the key's cache (it is then the most recently used).
func (p *promptCaches[C]) get(key string) (prompt []int, state C, ok bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	e := p.m[key]
	if e == nil {
		return nil, state, false
	}
	p.tick++
	e.used = p.tick
	return e.prompt, e.state, true
}

// has: the key has a cache.
func (p *promptCaches[C]) has(key string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.m[key] != nil
}

func (p *promptCaches[C]) len() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.m)
}

// put keeps the state after prompt as the key's cache; it hands back the states to free: the key's old one, and the
// least recently used others while more than limit are kept.
func (p *promptCaches[C]) put(key string, prompt []int, state C, limit int) (freed []C) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.m == nil {
		p.m = map[string]*promptEntry[C]{}
	}
	if old := p.m[key]; old != nil {
		clear(old.prompt)
		freed = append(freed, old.state)
	}
	p.tick++
	p.m[key] = &promptEntry[C]{prompt: prompt, state: state, used: p.tick}
	for len(p.m) > max(limit, 1) {
		s, ok := p.oldestLocked(key)
		if !ok {
			break
		}
		freed = append(freed, s)
	}
	return freed
}

// dropOldest drops the least recently used cache but except's; ok: there was one.
func (p *promptCaches[C]) dropOldest(except string) (state C, ok bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.oldestLocked(except)
}

func (p *promptCaches[C]) oldestLocked(except string) (state C, ok bool) {
	var key string
	var e *promptEntry[C]
	for k, x := range p.m {
		if k != except && (e == nil || x.used < e.used) {
			key, e = k, x
		}
	}
	if e == nil {
		return state, false
	}
	delete(p.m, key)
	clear(e.prompt)
	return e.state, true
}

// drop removes the key's cache; ok: it had one (its state is to be freed).
func (p *promptCaches[C]) drop(key string) (state C, ok bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	e := p.m[key]
	if e == nil {
		return state, false
	}
	delete(p.m, key)
	clear(e.prompt)
	return e.state, true
}

// dropAll removes every cache and hands back the states to free.
func (p *promptCaches[C]) dropAll() (freed []C) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for k, e := range p.m {
		clear(e.prompt)
		freed = append(freed, e.state)
		delete(p.m, k)
	}
	return freed
}
