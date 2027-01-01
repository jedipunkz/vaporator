package report

import (
	"math"
	"strings"
	"testing"

	"github.com/jedipunkz/vaporator/internal/facts"
	"github.com/jedipunkz/vaporator/internal/score"
)

func TestStats(t *testing.T) {
	v := func(x float64) score.Value { return score.Value{Score: &x} }
	s := stats([]score.Value{v(1), v(4), {Reason: "N/A is not zero"}, v(2), v(3)})
	if *s.Mean != 2.5 || *s.Median != 2.5 || math.Abs(*s.Stdev-math.Sqrt(5.0/3)) > 1e-9 || s.Scored != 4 {
		t.Errorf("got %v %v %v %d", *s.Mean, *s.Median, *s.Stdev, s.Scored)
	}
	if s := stats([]score.Value{v(1)}); *s.Mean != 1 || s.Stdev != nil {
		t.Error("one value has no standard deviation")
	}
	if s := stats([]score.Value{{}}); s.Mean != nil {
		t.Error("no value has no mean")
	}
}

func TestTableEscapesControlCharacters(t *testing.T) {
	var b strings.Builder
	r := score.Result{ID: "a", Facts: []facts.Comparison{
		{Field: "cause", Ref: "x", Hyp: "\x1b[31m", Result: facts.Contradiction},
	}}
	if err := Table(&b, Config{Backend: "none"}, []score.Result{r, {FactF1: score.Value{Reason: "a\x1b[2J"}}}); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(b.String(), "\x1b") {
		t.Errorf("escape sequence in %q", b.String())
	}
}

func TestTable(t *testing.T) {
	v := func(x float64) score.Value { return score.Value{Score: &x} }
	r := score.Result{Precision: v(0.5), Recall: v(1), FactF1: v(0.667), Facts: []facts.Comparison{
		{Field: "target", Ref: "API", Hyp: "API", Result: facts.Match},
		{Field: "others", Hyp: "x", Result: facts.Added},
	}}
	for i := range r.Metrics {
		r.Metrics[i] = v(0.25)
	}
	r.Metrics[5] = score.Value{Reason: "no model"}
	var b strings.Builder
	if err := Table(&b, Config{Backend: "none"}, []score.Result{r}); err != nil {
		t.Fatal(err)
	}
	want := `Facts
  match  contradiction  missing  added  precision  recall     F1
      1              0        0      1      0.500   1.000  0.667

Differences
  added: others
    hyp  "x"

Similarity (does not affect the exit code)
   BLEU  ROUGE-L  METEOR  CIDEr-D  SPICE-LLM  BERTScore
  0.250    0.250   0.250    0.250      0.250        N/A

Not available
  BERTScore  no model
`
	if b.String() != want {
		t.Errorf("got\n%s\nwant\n%s", b.String(), want)
	}
}
