package llm

import (
	"encoding/json"
	"os"
	"slices"
	"testing"
)

func qwen4Config(t *testing.T) *Config {
	t.Helper()
	raw, err := os.ReadFile("testdata/qwen4_config.json")
	if err != nil {
		t.Fatal(err)
	}
	c, err := ParseConfig(raw)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// Qwen4-35B-A3B's config.json (mlx-community): 40 layers, every fourth full attention with the indexer, one PLE
// layer (the second), four hyper-connection streams.
func TestParseConfigQwen4(t *testing.T) {
	c := qwen4Config(t)
	if !c.Qwen4() || !c.Hybrid() || c.HCCount != 4 || c.HCLowRank != 256 || c.Layers != 40 {
		t.Fatalf("%+v", c)
	}
	if c.attentionLayers() != 10 || c.IsLinear(3) || !c.IsLinear(0) || !c.IsLinear(38) || c.IsLinear(39) {
		t.Fatalf("layer types %v", c.LayerTypes)
	}
	if k, ok := c.IsPLE(1); !ok || k != 0 {
		t.Fatal("layer 1 is the PLE layer (ple_layer_ids counts from 1)")
	}
	if _, ok := c.IsPLE(2); ok {
		t.Fatal("layer 2 has no PLE")
	}
	if c.IdxHeads != 4 || c.IdxKVHeads != 1 || c.IdxHeadDim != 128 || c.IdxBudget != 2048 || c.IdxRatio != 4 {
		t.Fatalf("indexer %+v", c)
	}
	if c.NGramSize != 3 || c.HeadsPerNGram != 8 || c.PLEDim != 2048 || c.PLEConvK != 4 || c.Seed != 1234 || c.NGramEOS != 248044 {
		t.Fatalf("n-gram %+v", c)
	}
	if !c.GateSigmoid || !c.AttnGate || !c.NormTopK || c.PartialRotary != 0.25 || c.RopeTheta != 1e7 || c.MTPLayers != 1 {
		t.Fatalf("%+v", c)
	}
	if c.ToolFormat() != "qwen4" {
		t.Fatal(c.ToolFormat())
	}
	if got := c.KVBytesPerToken(); got != 10*2*2*256*2 {
		t.Fatalf("KV bytes per token %d", got)
	}
}

// The n-gram hash's constants and rows match mlx-lm's NGramEmbedding (testdata written by mlx-lm's qwen4_exp).
func TestNGramHash(t *testing.T) {
	var ref struct {
		EOS     int       `json:"eos"`
		Mults   []int64   `json:"mults"`
		Sizes   []int64   `json:"sizes"`
		Offsets []int64   `json:"offsets"`
		History []int     `json:"history"`
		Rows    [][]int64 `json:"rows"`
	}
	raw, err := os.ReadFile("testdata/qwen4_ngram.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	h := newNGramHash(qwen4Config(t), 0)
	if h.eos != ref.EOS || !slices.Equal(h.mults, ref.Mults) || !slices.Equal(h.sizes, ref.Sizes) || !slices.Equal(h.offsets, ref.Offsets) {
		t.Fatalf("constants:\n got %v %v %v\nwant %v %v %v", h.mults, h.sizes, h.offsets, ref.Mults, ref.Sizes, ref.Offsets)
	}
	got := h.rows(ref.History)
	if len(got) != len(ref.Rows) {
		t.Fatalf("%d rows, want %d", len(got), len(ref.Rows))
	}
	for i := range got {
		if !slices.Equal(got[i], ref.Rows[i]) {
			t.Errorf("token %d: %v, want %v", i, got[i], ref.Rows[i])
		}
	}
}
