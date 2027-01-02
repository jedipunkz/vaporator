package report

import (
	"fmt"
	"strings"

	"github.com/jedipunkz/vaporator/internal/facts"
	"github.com/jedipunkz/vaporator/internal/score"
)

// Exit codes. With several cases, the highest one wins.
const (
	ExitOK    = 0 // neither of the below, or --no-llm
	ExitFail  = 1 // a fact contradicts the trusted text, no fact matches, or a rate is under its --min flag
	ExitError = 2 // an error, or the facts of a case could not be compared
)

// Outcome is the exit code and why it is what it is.
type Outcome struct {
	ExitCode int      `json:"exit_code"`
	Reasons  []Reason `json:"reasons"`
}

// Reason has no ID if it applies to all cases, or if the only case has none.
type Reason struct {
	ID     string `json:"id,omitempty"`
	Reason string `json:"reason"`
}

// Judge is the only place that decides the exit code, so that the reasons that
// are printed are always those of the exit code.
func Judge(cfg Config, rs []score.Result) Outcome {
	if cfg.Backend == "none" {
		return Outcome{ExitOK, []Reason{{Reason: "facts were not compared, because of --no-llm"}}}
	}
	out := Outcome{ExitCode: ExitOK}
	for _, r := range rs {
		add := func(code int, format string, args ...any) {
			out.ExitCode = max(out.ExitCode, code)
			out.Reasons = append(out.Reasons, Reason{r.ID, fmt.Sprintf(format, args...)})
		}
		if r.Facts == nil {
			add(ExitError, "facts were not compared: %s", r.Recall.Reason)
			continue
		}
		if n := facts.Count(r.Facts).Contradiction; n > 0 {
			// Not "of N facts": several facts can be about one finding.
			s := "s"
			if n == 1 {
				s = ""
			}
			add(ExitFail, "%d contradiction%s with the trusted text", n, s)
		}
		if recall := r.Recall.Score; recall == nil {
			add(ExitError, "the trusted text has no facts")
		} else {
			if *recall == 0 {
				add(ExitFail, "no fact of the trusted text matches")
			}
			if *recall < cfg.MinRecall {
				add(ExitFail, "recall %.3f is under --min-recall %g", *recall, cfg.MinRecall)
			}
		}
		// Without facts in the generated text there is no precision, but then recall is 0.
		if p := r.Precision.Score; p != nil && *p < cfg.MinPrecision {
			add(ExitFail, "precision %.3f is under --min-precision %g", *p, cfg.MinPrecision)
		}
	}
	if out.ExitCode == ExitOK {
		out.Reasons = []Reason{{Reason: "no extracted fact contradicts the trusted text, but this does not prove that the whole text is right"}}
	}
	return out
}

func outcome(b *strings.Builder, o Outcome) {
	fmt.Fprintf(b, "Result: exit code %d\n", o.ExitCode)
	for _, r := range o.Reasons {
		id := ""
		if r.ID != "" {
			id = "[" + oneLine(r.ID) + "] "
		}
		fmt.Fprintf(b, "  %s%s\n", id, oneLine(r.Reason))
	}
	b.WriteString("\n")
}
