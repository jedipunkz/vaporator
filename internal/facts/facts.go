// Package facts extracts seven facts from incident reports with an LLM and
// compares those of a trusted text with those of a generated one.
package facts

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

// Facts is what a report says. nil means that the report does not say.
type Facts struct {
	Target    *string  `json:"target"`
	Cause     *string  `json:"cause"`
	Scope     *string  `json:"scope"` // all or partial
	Value     *float64 `json:"value"`
	Unit      *string  `json:"unit"` // percent, count or minute
	Action    *string  `json:"action"`
	Recovered *bool    `json:"recovered"`
}

// Fields is the order of the results that Compare returns.
var Fields = [...]string{"target", "cause", "scope", "value", "unit", "action", "recovered"}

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
	if f.Unit != nil && !slices.Contains(units, *f.Unit) {
		return fmt.Errorf("unit is %q, want one of %v or null", *f.Unit, units)
	}
	for _, s := range []*string{f.Target, f.Cause, f.Action} {
		if s != nil && strings.TrimSpace(*s) == "" {
			return errors.New("a text field is empty (write null if the text does not say)")
		}
	}
	return nil
}

// Result is the outcome of comparing one field.
type Result string

const (
	BothNull      Result = "both_null"
	Match         Result = "match"
	Contradiction Result = "contradiction" // both have a value, but they differ
	Missing       Result = "missing"       // only the reference has a value
	Added         Result = "added"         // only the generated text has a value
)

// Comparison is the result of one field with the values that led to it.
type Comparison struct {
	Field  string `json:"field"`
	Ref    any    `json:"ref"`
	Hyp    any    `json:"hyp"`
	Result Result `json:"result"`
}

// compare compares every field. same decides whether two free texts that are
// written differently mean the same.
func compare(ref, hyp Facts, same func(field string) bool) []Comparison {
	text := func(field string) func(a, b string) bool {
		return func(a, b string) bool { return normalize(a) == normalize(b) || same(field) }
	}
	return []Comparison{
		one("target", ref.Target, hyp.Target, text("target")),
		one("cause", ref.Cause, hyp.Cause, text("cause")),
		one("scope", ref.Scope, hyp.Scope, equal),
		one("value", ref.Value, hyp.Value, equal),
		one("unit", ref.Unit, hyp.Unit, equal),
		one("action", ref.Action, hyp.Action, text("action")),
		one("recovered", ref.Recovered, hyp.Recovered, equal),
	}
}

func equal[T comparable](a, b T) bool { return a == b }

func one[T any](field string, ref, hyp *T, eq func(a, b T) bool) Comparison {
	c := Comparison{Field: field}
	if ref != nil {
		c.Ref = *ref
	}
	if hyp != nil {
		c.Hyp = *hyp
	}
	switch {
	case ref == nil && hyp == nil:
		c.Result = BothNull
	case ref == nil:
		c.Result = Added
	case hyp == nil:
		c.Result = Missing
	case eq(*ref, *hyp):
		c.Result = Match
	default:
		c.Result = Contradiction
	}
	return c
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

// F1 is the FactF1 of a comparison. ok is false when neither text has a fact.
func F1(cs []Comparison) (f1 float64, ok bool) {
	var tp, fp, fn int
	for _, c := range cs {
		switch c.Result {
		case Match:
			tp++
		case Contradiction: // a wrong value is also a missing right value
			fp++
			fn++
		case Missing:
			fn++
		case Added:
			fp++
		}
	}
	if tp+fp+fn == 0 {
		return 0, false
	}
	return 2 * float64(tp) / float64(2*tp+fp+fn), true
}

// Verdict is the answer to "are the facts right?".
type Verdict string

const (
	Pass    Verdict = "PASS"
	Review  Verdict = "REVIEW"  // a fact is on one side only
	Fail    Verdict = "FAIL"    // a fact contradicts the reference
	Unknown Verdict = "UNKNOWN" // the facts could not be compared
	Skipped Verdict = "SKIPPED" // the user turned the LLM off
)

// Judge does not use F1, because one wrong fact among six right ones still
// gives a high F1.
func Judge(cs []Comparison) Verdict {
	v := Unknown // stays when no text has a fact: nothing was verified
	for _, c := range cs {
		switch c.Result {
		case Contradiction:
			return Fail
		case Missing, Added:
			v = Review
		case Match:
			if v == Unknown {
				v = Pass
			}
		}
	}
	return v
}
