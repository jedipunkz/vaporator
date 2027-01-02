package report

import (
	"math"
	"reflect"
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
		{Field: "cause", Ref: "x", Hyp: "\x1b[31m", Result: facts.Contradiction, RefQuote: "a\x1b[2J", HypQuote: "b\x1b[2J"},
	}}
	if err := Table(&b, Config{Backend: "api"}, []score.Result{r, {ID: "\x1b[1m", Recall: score.Value{Reason: "a\x1b[2J"}, FactF1: score.Value{Reason: "a\x1b[2J"}}}); err != nil {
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
	if err := Table(&b, Config{Backend: "api", BackendVersion: "v1", Model: "m", MinPrecision: 0.6}, []score.Result{r}); err != nil {
		t.Fatal(err)
	}
	want := `Result: exit code 1
  precision 0.500 is under --min-precision 0.6

Facts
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

Run
  backend  api, v1
  model    m
  usage    0 calls, 0 input tokens, 0 output tokens
`
	if b.String() != want {
		t.Errorf("got\n%s\nwant\n%s", b.String(), want)
	}
}

func TestJudge(t *testing.T) {
	v := func(x float64) score.Value { return score.Value{Score: &x} }
	wrong := facts.Comparison{Field: "cause", Ref: "x", Hyp: "y", Result: facts.Contradiction}
	match := facts.Comparison{Field: "target", Ref: "x", Hyp: "x", Result: facts.Match}
	rs := []score.Result{
		{ID: "right", Precision: v(1), Recall: v(1), Facts: []facts.Comparison{match}},
		{ID: "wrong", Precision: v(0), Recall: v(0), Facts: []facts.Comparison{wrong, wrong}},
	}
	// Every reason of a case is listed, and a case without one is not.
	got := Judge(Config{Backend: "api", MinRecall: 0.5, MinPrecision: 0.25}, rs)
	want := Outcome{ExitFail, []Reason{
		{"wrong", "2 contradictions with the trusted text"},
		{"wrong", "no fact of the trusted text matches"},
		{"wrong", "recall 0.000 is under --min-recall 0.5"},
		{"wrong", "precision 0.000 is under --min-precision 0.25"},
	}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %+v, want %+v", got, want)
	}
	// A trusted text without facts is an error, also next to a contradiction.
	got = Judge(Config{Backend: "api"}, []score.Result{{Precision: v(0), Facts: []facts.Comparison{{Field: "cause", Hyp: "y", Result: facts.Contradiction}}}})
	want = Outcome{ExitError, []Reason{
		{"", "1 contradiction with the trusted text"},
		{"", "the trusted text has no facts"},
	}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %+v, want %+v", got, want)
	}
}

func TestContradictedCases(t *testing.T) {
	v := func(x float64) score.Value { return score.Value{Score: &x} }
	wrong := facts.Comparison{Field: "cause", Ref: "x", Hyp: "y", Result: facts.Contradiction}
	match := facts.Comparison{Field: "target", Ref: "x", Hyp: "x", Result: facts.Match}
	rs := []score.Result{
		{ID: "right", Precision: v(1), Recall: v(1), FactF1: v(1), Facts: []facts.Comparison{match}},
		{ID: "wrong", Precision: v(0), Recall: v(0), FactF1: v(0), Facts: []facts.Comparison{wrong, wrong}},
		{ID: "failed"},
	}
	var b strings.Builder
	if err := Table(&b, Config{Backend: "api"}, rs); err != nil {
		t.Fatal(err)
	}
	// Two contradictions in one case are one case, and the failed case is not counted.
	want := `
  total             1              2        0      0
  contradicted                   1/2
  mean                                                    0.500   0.500  0.500
`
	if !strings.Contains(b.String(), want) {
		t.Errorf("got\n%s\nwant\n%s", b.String(), want)
	}
	b.Reset()
	if err := JSON(&b, Config{Backend: "api"}, rs); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), `"contradicted": 1,`) {
		t.Errorf("no number of contradicted cases in\n%s", b.String())
	}
}

func TestQuotes(t *testing.T) {
	r := score.Result{Facts: []facts.Comparison{
		{Field: "cause", Ref: "x", Hyp: "x", Result: facts.Match, RefQuote: "only in the JSON"},
		{Field: "cause", Hyp: "x", Result: facts.Contradiction, RefQuote: "not \"x\""},
		{Field: "others", Ref: "y", Hyp: "z", Result: facts.Contradiction, RefQuote: "y at 1", HypQuote: "z at 1"},
	}}
	var b strings.Builder
	if err := Table(&b, Config{Backend: "api"}, []score.Result{r}); err != nil {
		t.Fatal(err)
	}
	want := `Differences
  contradiction: cause
    hyp        "x"
    ref quote  "not \"x\""
  contradiction: others
    ref        "y"
    hyp        "z"
    ref quote  "y at 1"
    hyp quote  "z at 1"

`
	if !strings.Contains(b.String(), want) || strings.Contains(b.String(), "JSON") {
		t.Errorf("got\n%s\nwant\n%s", b.String(), want)
	}
	b.Reset()
	if err := JSON(&b, Config{Backend: "api"}, []score.Result{r}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), `"ref_quote": "only in the JSON"`) || strings.Count(b.String(), "hyp_quote") != 1 {
		t.Errorf("wrong quotes in\n%s", b.String())
	}
}

func TestFindingsCountOnce(t *testing.T) {
	r := score.Result{ID: "a", Recall: score.Value{Score: new(0.5)}, Facts: []facts.Comparison{
		{Field: "cause", Ref: "x", Hyp: "y", Result: facts.Contradiction, Finding: 2},
		{Field: "recovered", Ref: true, Hyp: false, Result: facts.Contradiction, Finding: 1},
		{Field: "others", Hyp: "still down", Result: facts.Contradiction, Finding: 1},
	}}
	if got := Judge(Config{Backend: "api"}, []score.Result{r}).Reasons[0].Reason; got != "2 contradictions with the trusted text" {
		t.Errorf("got %q", got)
	}
	// The numbers start again in every case.
	if n, _, _ := total([]score.Result{r, r}); n.Contradiction != 4 {
		t.Errorf("total = %+v", n)
	}
	var b strings.Builder
	if err := Table(&b, Config{Backend: "api"}, []score.Result{r}); err != nil {
		t.Fatal(err)
	}
	want := `Differences
  [a] contradiction: recovered
    ref  true
    hyp  false
  [a] contradiction: others (same finding)
    hyp  "still down"
  [a] contradiction: cause
    ref  "x"
    hyp  "y"
`
	if !strings.Contains(b.String(), want) {
		t.Errorf("got\n%s\nwant\n%s", b.String(), want)
	}
}
