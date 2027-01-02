// Package facts extracts facts from incident reports with an LLM and compares
// those of a trusted text with those of a generated one.
package facts

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

// Facts is what a report says. nil means that the report does not say.
type Facts struct {
	Target    *string    `json:"target"`
	Cause     *string    `json:"cause"`
	Scope     *string    `json:"scope"` // all or partial
	Values    []Quantity `json:"values"`
	Action    *string    `json:"action"`
	Recovered *bool      `json:"recovered"`
	Others    []string   `json:"others"` // what the other fields cannot hold
}

// Quantity is a number with what it counts, because two reports can use the
// same number for different things.
type Quantity struct {
	Of    string  `json:"of"`
	Value float64 `json:"value"`
	Unit  string  `json:"unit"` // percent, count or minute
}

func (q Quantity) String() string {
	return q.Of + " " + strconv.FormatFloat(q.Value, 'f', -1, 64) + " " + q.Unit
}

// Fields is the order of the results that Compare returns.
var Fields = [...]string{"target", "cause", "scope", "values", "action", "recovered", "others"}

var (
	scopes = []string{"all", "partial"}
	units  = []string{"percent", "count", "minute"}
)

// ParseFacts reads facts that a person wrote. Every field must be there, so
// that a forgotten field is not taken for "the report does not say".
func ParseFacts(raw []byte) (*Facts, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return nil, err
	}
	for _, name := range Fields {
		if _, ok := fields[name]; !ok {
			return nil, fmt.Errorf("missing field %q (write null if the text does not say)", name)
		}
		delete(fields, name)
	}
	for name := range fields {
		return nil, fmt.Errorf("unknown field %q", name)
	}
	var f Facts
	if err := json.Unmarshal(raw, &f); err != nil {
		return nil, err
	}
	return &f, f.check()
}

func (f *Facts) check() error {
	if f.Scope != nil && !slices.Contains(scopes, *f.Scope) {
		return fmt.Errorf("scope is %q, want one of %v or null", *f.Scope, scopes)
	}
	for _, q := range f.Values {
		if !slices.Contains(units, q.Unit) {
			return fmt.Errorf("unit is %q, want one of %v", q.Unit, units)
		}
		if strings.TrimSpace(q.Of) == "" {
			return errors.New("a value does not say what it counts")
		}
	}
	for _, s := range f.Others {
		if strings.TrimSpace(s) == "" {
			return errors.New("an item of others is empty")
		}
	}
	for _, s := range []*string{f.Target, f.Cause, f.Action} {
		if s != nil && strings.TrimSpace(*s) == "" {
			return errors.New("a text field is empty (write null if the text does not say)")
		}
	}
	return nil
}

// Result is the outcome of comparing one fact.
type Result string

const (
	Match         Result = "match"
	Contradiction Result = "contradiction"
	Missing       Result = "missing" // only the reference says it
	Added         Result = "added"   // only the generated text says it
)

// Comparison is the result of one fact. Ref or Hyp is nil when the fact was
// extracted from the other text only, which can also happen to a match.
type Comparison struct {
	Field  string `json:"field"`
	Ref    any    `json:"ref"`
	Hyp    any    `json:"hyp"`
	Result Result `json:"result"`
	// Passages of the trusted and of the generated text that show a match or a
	// contradiction. They are empty if code found the result without the LLM.
	RefQuote string `json:"ref_quote,omitempty"`
	HypQuote string `json:"hyp_quote,omitempty"`
	// Finding is the number of a contradiction. Comparisons of one case with the
	// same number are about the same wrong statement.
	Finding int `json:"finding,omitempty"`
}

// normalize removes differences in width, case, spaces and punctuation.
func normalize(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) || r == '。' || r == '、' {
			return -1
		}
		return unicode.ToLower(r)
	}, norm.NFKC.String(s))
}

// Counts is the number of facts with each result, but a finding with several
// contradictions counts once. They are shown next to the rates, because one
// contradiction among many matches still gives a high F1.
type Counts struct {
	Match         int `json:"match"`
	Contradiction int `json:"contradiction"`
	Missing       int `json:"missing"`
	Added         int `json:"added"`
}

// Count counts the comparisons of one case.
func Count(cs []Comparison) Counts {
	var n Counts
	seen := map[int]bool{}
	for _, c := range cs {
		switch c.Result {
		case Match:
			n.Match++
		case Contradiction:
			if c.Finding == 0 || !seen[c.Finding] {
				n.Contradiction++
			}
			seen[c.Finding] = true
		case Missing:
			n.Missing++
		case Added:
			n.Added++
		}
	}
	return n
}

// Rates says how many facts of each text the other one confirms. A rate is nil
// when its text has no facts.
func Rates(cs []Comparison) (precision, recall, f1 *float64) {
	var refs, hyps, refMatches, hypMatches float64
	for _, c := range cs {
		if c.Ref != nil {
			refs++
			if c.Result == Match {
				refMatches++
			}
		}
		if c.Hyp != nil {
			hyps++
			if c.Result == Match {
				hypMatches++
			}
		}
	}
	if hyps > 0 {
		precision = new(hypMatches / hyps)
	}
	if refs > 0 {
		recall = new(refMatches / refs)
	}
	if precision != nil && recall != nil {
		f1 = new(0.0)
		if sum := *precision + *recall; sum > 0 {
			*f1 = 2 * *precision * *recall / sum
		}
	}
	return precision, recall, f1
}
