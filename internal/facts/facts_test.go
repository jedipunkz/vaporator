package facts

import (
	"math"
	"strings"
	"testing"
)

const pool = `{"target":"payment API","cause":"pool exhausted","scope":null,"value":12,"unit":"percent","action":"raised the limit","recovered":true}`

func parse(t *testing.T, s string) Facts {
	t.Helper()
	f, err := ParseFacts([]byte(s))
	if err != nil {
		t.Fatal(err)
	}
	return *f
}

func TestCompare(t *testing.T) {
	no := func(string) bool { return false }
	yes := func(string) bool { return true }
	for _, tt := range []struct {
		name    string
		old, by string
		same    func(string) bool
		f1      float64
		verdict Verdict
	}{
		{"same", "", "", no, 1, Pass},
		{"width and spaces do not count", "payment API", "PAYMENT\uff21\uff30\uff29", no, 1, Pass},
		{"paraphrase", "pool exhausted", "ran out of connections", yes, 1, Pass},
		{"other cause", "pool exhausted", "certificate expired", no, 5.0 / 6, Fail},
		{"not recovered", "true", "false", yes, 5.0 / 6, Fail},
		{"missing", "true", "null", no, 10.0 / 11, Review},
		{"added", `"scope":null`, `"scope":"all"`, no, 12.0 / 13, Review},
		{"contradiction wins over missing", `12,"unit":"percent"`, `50,"unit":null`, no, 8.0 / 11, Fail},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cs := compare(parse(t, pool), parse(t, strings.Replace(pool, tt.old, tt.by, 1)), tt.same)
			if f1, ok := F1(cs); !ok || math.Abs(f1-tt.f1) > 1e-9 {
				t.Errorf("F1 = %v %v, want %v", f1, ok, tt.f1)
			}
			if v := Judge(cs); v != tt.verdict {
				t.Errorf("verdict = %s, want %s", v, tt.verdict)
			}
		})
	}
}

func TestNoFactsIsNotAPass(t *testing.T) {
	cs := compare(Facts{}, Facts{}, nil)
	if _, ok := F1(cs); ok {
		t.Error("F1 of nothing is ok")
	}
	if v := Judge(cs); v != Unknown {
		t.Errorf("verdict = %s", v)
	}
}

func TestParseFactsRejects(t *testing.T) {
	for _, r := range [][2]string{
		{`"scope":null,`, ``},
		{`"scope"`, `"scopes"`},
		{`"scope":null`, `"scope":null,"x":1`},
		{`"percent"`, `"%"`},
		{`null`, `"some"`},
		{`"payment API"`, `""`},
		{`12`, `"12"`},
	} {
		if _, err := ParseFacts([]byte(strings.Replace(pool, r[0], r[1], 1))); err == nil {
			t.Errorf("%s -> %s: no error", r[0], r[1])
		}
	}
}
