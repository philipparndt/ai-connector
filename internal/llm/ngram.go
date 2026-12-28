package llm

// Qwen4's n-gram hash (mlx-lm's qwen4_exp NGramEmbedding, MIT): every token's 2-gram and 3-gram (…, up to
// ngram_size) are hashed into tables of prime sizes, heads_per_ngram tables per n-gram. The constants follow from
// the configuration; the checkpoint carries them too (checked when the model loads).

const (
	gamma64 = 0x9E3779B97F4A7C15
	mix1    = 0xBF58476D1CE4E5B9
	mix2    = 0x94D049BB133111EB
	prime1  = 10007
)

// ngramHash is one PLE layer's hash: a multiplier per position of the n-gram, the size of each head's table and
// its first row in the checkpoint's single table.
type ngramHash struct {
	n, perNGram, eos int
	mults            []int64
	sizes, offsets   []int64
}

func isPrime(v int64) bool {
	if v < 2 {
		return false
	}
	if v%2 == 0 {
		return v == 2
	}
	for d := int64(3); d*d <= v; d += 2 {
		if v%d == 0 {
			return false
		}
	}
	return true
}

// nthPrimeAfter is the count-th prime above start.
func nthPrimeAfter(start int64, count int) int64 {
	p := start
	for range count {
		p++
		for !isPrime(p) {
			p++
		}
	}
	return p
}

func splitmix64(v uint64) uint64 {
	v += gamma64
	v = (v ^ (v >> 30)) * mix1
	v = (v ^ (v >> 27)) * mix2
	return v ^ (v >> 31)
}

// newNGramHash is the hash of the ple-th PLE layer (0-based among them).
func newNGramHash(c *Config, ple int) ngramHash {
	h := ngramHash{n: c.NGramSize, perNGram: c.HeadsPerNGram, eos: c.NGramEOS}
	heads := (c.NGramSize - 1) * c.HeadsPerNGram
	var total int64
	for k := range heads {
		g := ple*heads + k
		s := nthPrimeAfter(int64(c.NGramVocabBase)-1, g+1)
		h.sizes = append(h.sizes, s)
		h.offsets = append(h.offsets, total)
		total += s
	}
	// odd multipliers small enough that token × multiplier fits in an int64
	half := uint64(max(1, (1<<63-1)/int64(max(c.Vocab, 1))/2))
	seed := uint64(c.Seed + prime1*int64(ple))
	for i := range c.NGramSize {
		h.mults = append(h.mults, int64(2*(splitmix64(seed+gamma64*uint64(i+1))%half)+1))
	}
	return h
}

// rows are the table rows (per head, within its own table) of each new token: history holds the n−1 tokens before
// them (EOS at the start of a conversation), then the new tokens. A token past an EOS reads as EOS (transformers'
// _shift_right_ignore_eos). The GPU computes the same (ple.ngramRows); this is its reference.
func (h ngramHash) rows(history []int) [][]int64 {
	n := h.n
	newN := len(history) - (n - 1)
	out := make([][]int64, newN)
	for t := range newN {
		// x[t], x[t−1], …: the older ones are EOS once an EOS came
		toks := make([]int64, n)
		toks[0] = int64(history[n-1+t])
		toks[1] = int64(history[n-2+t])
		for s := 2; s < n; s++ {
			if toks[s-1] == int64(h.eos) {
				toks[s] = int64(h.eos)
			} else {
				toks[s] = int64(history[n-1-s+t])
			}
		}
		mixed := toks[0] * h.mults[0]
		for s := 1; s < n; s++ {
			mixed ^= toks[s] * h.mults[s]
			lo := (s - 1) * h.perNGram
			for k := lo; k < lo+h.perNGram; k++ {
				out[t] = append(out[t], mixed%h.sizes[k])
			}
		}
	}
	return out
}
