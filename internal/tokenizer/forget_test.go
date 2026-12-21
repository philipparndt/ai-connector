package tokenizer

import "testing"

// Forget drops the words the tokenizer remembered (a private chat's are not kept).
func TestForget(t *testing.T) {
	tk := &Tokenizer{cache: map[string][]int{}}
	tk.remember("secret", []int{1, 2})
	if len(tk.cache) != 1 {
		t.Fatal("not remembered")
	}
	tk.Forget()
	if len(tk.cache) != 0 {
		t.Fatalf("still remembered: %v", tk.cache)
	}
}
