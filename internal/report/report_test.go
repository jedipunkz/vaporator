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
	r := score.Result{Verdict: facts.Fail, FactF1: score.Value{Reason: "a\x1b[2J"}, Facts: []facts.Comparison{
		{Field: "cause", Ref: "x", Hyp: "\x1b[31m", Result: facts.Contradiction},
	}}
	if err := Table(&b, Config{Backend: "none"}, []score.Result{r}); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(b.String(), "\x1b") {
		t.Errorf("escape sequence in %q", b.String())
	}
}
