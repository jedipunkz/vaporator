package metrics

import (
	"bufio"
	"context"
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"
)

// The means over six incidents that https://jedipunkz.rocks/post/llm-metrics-go/
// reports. They guard against a change in how words are split.
func TestArticleMeans(t *testing.T) {
	want := map[string][5]float64{
		"paraphrase": {0.095, 0.403, 0.462, 1.203, 0.784},
		"wrong":      {0.874, 0.937, 0.972, 8.467, 0.983},
	}
	f, err := os.Open("../../testdata/cases.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	type line struct{ ID, Ref, Hyp string }
	var cases []line
	for s := bufio.NewScanner(f); s.Scan(); {
		var l line
		if err := json.Unmarshal(s.Bytes(), &l); err != nil {
			t.Fatal(err)
		}
		cases = append(cases, l)
	}
	tok, err := NewTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	var refs [][][]string
	seen := map[string]bool{}
	for _, c := range cases {
		if !seen[c.Ref] {
			seen[c.Ref] = true
			refs = append(refs, [][]string{Surfaces(tok.Tokenize(c.Ref, Japanese))})
		}
	}
	cider := NewCIDEr(refs)

	// The model is too large for the repository.
	var emb *Embedder
	if dir := os.Getenv("VAPORATOR_BERT_DIR"); dir != "" {
		if emb, err = NewEmbedder(context.Background(), dir); err != nil {
			t.Fatal(err)
		}
		defer emb.Close()
		if _, err := emb.Embed(context.Background(), strings.Repeat("incident ", 600)); err != ErrTooLong {
			t.Errorf("long text: got %v, want ErrTooLong", err)
		}
	}

	got := map[string]*[5]float64{"paraphrase": {}, "wrong": {}}
	for _, c := range cases {
		_, kind, _ := strings.Cut(c.ID, "/")
		if got[kind] == nil {
			continue // the article does not score this kind
		}
		hyp, ref := tok.Tokenize(c.Hyp, Japanese), tok.Tokenize(c.Ref, Japanese)
		h, r := Surfaces(hyp), [][]string{Surfaces(ref)}
		s := [5]float64{BLEU(h, r), ROUGEL(h, r, 1), METEOR(hyp, [][]Token{ref}), cider.Score(h, r)}
		if emb != nil {
			hv, err := emb.Embed(context.Background(), c.Hyp)
			if err != nil {
				t.Fatal(err)
			}
			rv, err := emb.Embed(context.Background(), c.Ref)
			if err != nil {
				t.Fatal(err)
			}
			s[4] = BERTScore(hv, rv)
		}
		for i, v := range s {
			got[kind][i] += v / 6
		}
	}
	for kind, w := range want {
		for i, name := range []string{"BLEU", "ROUGE-L", "METEOR", "CIDEr-D", "BERTScore"} {
			if name == "BERTScore" && emb == nil {
				continue
			}
			if math.Abs(got[kind][i]-w[i]) > 0.0006 {
				t.Errorf("%s %s: got %.4f, want %.3f", kind, name, got[kind][i], w[i])
			}
		}
	}
}
