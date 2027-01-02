package facts

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/jedipunkz/vaporator/internal/llm"
)

const pool = `{"target":"payment API","cause":"pool exhausted","scope":null,"values":[{"of":"error rate","value":12,"unit":"percent"}],"action":"raised the limit","recovered":true,"others":["detected at 14:09"]}`

func parse(t *testing.T, s string) Facts {
	t.Helper()
	f, err := ParseFacts([]byte(s))
	if err != nil {
		t.Fatal(err)
	}
	return *f
}

// answer is an LLM that always gives the same judgments. An empty one fails
// the test when it is asked.
type answer struct {
	t    *testing.T
	json string
}

func (a answer) Version() string { return "" }

func (a answer) Generate(context.Context, llm.Request) (json.RawMessage, llm.Usage, error) {
	if a.json == "" {
		a.t.Error("the LLM was asked")
	}
	return json.RawMessage(`{"judgments":[` + a.json + `]}`), llm.Usage{}, nil
}

func TestCompare(t *testing.T) {
	const paired = `{"id":"r1","result":"RESULT","counterpart":"h1"},{"id":"h1","result":"RESULT","counterpart":"r1"}`
	for _, tt := range []struct {
		name              string
		old, by           string
		judgments         string
		want              Counts
		precision, recall float64
	}{
		{"same", "", "", "", Counts{Match: 6}, 1, 1},
		{"width and spaces do not count", "payment API", "PAYMENT\uff21\uff30\uff29", "", Counts{Match: 6}, 1, 1},
		{"not recovered", "true", "false", "", Counts{Match: 5, Contradiction: 1}, 5.0 / 6, 5.0 / 6},
		{"no word on recovery", "true", "null", `{"id":"r5","result":"absent","counterpart":""}`, Counts{Match: 5, Missing: 1}, 1, 5.0 / 6},
		{"recovery overlooked", "true", "null", `{"id":"r5","result":"match","counterpart":""}`, Counts{Match: 6}, 1, 1},
		{"scope added", `"scope":null`, `"scope":"all"`, `{"id":"h3","result":"absent","counterpart":""}`, Counts{Match: 6, Added: 1}, 6.0 / 7, 1},
		{"scope overlooked", `"scope":null`, `"scope":"all"`, `{"id":"h3","result":"match","counterpart":""}`, Counts{Match: 7}, 1, 1},
		{"paraphrase", "payment API", "API for payments", strings.ReplaceAll(paired, "RESULT", "match"), Counts{Match: 6}, 1, 1},
		{"other target", "payment API", "login API", strings.ReplaceAll(paired, "RESULT", "contradiction"), Counts{Match: 5, Contradiction: 1}, 5.0 / 6, 5.0 / 6},
		{
			"same number of another thing", "error rate", "affected users",
			`{"id":"r3","result":"absent","counterpart":""},{"id":"h3","result":"absent","counterpart":""}`,
			Counts{Match: 5, Missing: 1, Added: 1}, 5.0 / 6, 5.0 / 6,
		},
		{
			"extracted from one text only, but both say it", `,"others":["detected at 14:09"]`, `,"others":[]`,
			`{"id":"r5","result":"match","counterpart":""}`, Counts{Match: 6}, 1, 1,
		},
		{
			"a contradiction stays when the sides disagree", "payment API", "login API",
			`{"id":"r1","result":"match","counterpart":"h1"},{"id":"h1","result":"contradiction","counterpart":"r1"}`,
			Counts{Match: 6, Contradiction: 1}, 5.0 / 6, 1,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := llm.NewClient(answer{t, tt.judgments}, 1)
			cs, err := Compare(t.Context(), c, "", "", parse(t, pool), parse(t, strings.Replace(pool, tt.old, tt.by, 1)))
			if err != nil {
				t.Fatal(err)
			}
			if got := Count(cs); got != tt.want {
				t.Errorf("counts = %+v, want %+v", got, tt.want)
			}
			p, r, _ := Rates(cs)
			if math.Abs(*p-tt.precision) > 1e-9 || math.Abs(*r-tt.recall) > 1e-9 {
				t.Errorf("precision %v, recall %v, want %v, %v", *p, *r, tt.precision, tt.recall)
			}
		})
	}
}

// recorder keeps the input of the last request.
type recorder struct {
	answer
	input string
}

func (r *recorder) Generate(ctx context.Context, req llm.Request) (json.RawMessage, llm.Usage, error) {
	r.input = req.Input
	return r.answer.Generate(ctx, req)
}

func TestOneSidedFieldsAreJudgedInWords(t *testing.T) {
	for _, tt := range []struct {
		field, value, fact string
		want               any
	}{
		{"scope", `"all"`, "the incident affected all users", "all"},
		{"scope", `"partial"`, "the incident affected some users", "partial"},
		{"recovered", "true", "the system recovered", true},
		{"recovered", "false", "the system did not recover", false},
	} {
		none := `{"target":null,"cause":null,"scope":null,"values":[],"action":null,"recovered":null,"others":[]}`
		one := parse(t, strings.Replace(none, `"`+tt.field+`":null`, `"`+tt.field+`":`+tt.value, 1))
		b := &recorder{answer: answer{t, `{"id":"r1","result":"absent","counterpart":""}`}}
		cs, err := Compare(t.Context(), llm.NewClient(b, 1), "", "", one, parse(t, none))
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(b.input, `"fact":"`+tt.fact+`"`) {
			t.Errorf("no %q in %s", tt.fact, b.input)
		}
		if len(cs) != 1 || cs[0] != (Comparison{Field: tt.field, Ref: tt.want, Result: Missing}) {
			t.Errorf("got %v", cs)
		}
	}
}

func TestCompareRejectsBadJudgments(t *testing.T) {
	r1 := `{"id":"r1","result":"match","counterpart":""}`
	for _, judgments := range []string{r1, r1 + "," + r1, r1 + `,{"id":"h9","result":"match","counterpart":""}`, r1 + `,{"id":"h1","result":"unsure","counterpart":""}`} {
		c := llm.NewClient(answer{t, judgments}, 1)
		_, err := Compare(t.Context(), c, "", "", parse(t, pool), parse(t, strings.Replace(pool, "payment", "login", 1)))
		if _, ok := errors.AsType[*llm.SchemaError](err); !ok {
			t.Errorf("%s: got %v, want a SchemaError", judgments, err)
		}
	}
}

// answers is an LLM that gives one answer after the other.
type answers []string

func (a *answers) Version() string { return "" }

func (a *answers) Generate(context.Context, llm.Request) (json.RawMessage, llm.Usage, error) {
	next := (*a)[0]
	*a = (*a)[1:]
	return json.RawMessage(next), llm.Usage{Calls: 1}, nil
}

func TestInvalidAnswersAreRetried(t *testing.T) {
	c := llm.NewClient(&answers{strings.Replace(pool, `"percent"`, `"%"`, 1), pool}, 1)
	f, err := Extract(t.Context(), c, "")
	if err != nil || f.Values[0].Unit != "percent" {
		t.Errorf("got %v %v", f, err)
	}

	r1 := `{"id":"r1","result":"match","counterpart":"h1"}`
	c = llm.NewClient(&answers{`{"judgments":[` + r1 + `]}`, `{"judgments":[` + r1 + `,{"id":"h1","result":"match","counterpart":"r1"}]}`}, 1)
	cs, err := Compare(t.Context(), c, "", "", parse(t, pool), parse(t, strings.Replace(pool, "payment API", "API for payments", 1)))
	if err != nil || Count(cs) != (Counts{Match: 6}) || c.Usage().Calls != 2 {
		t.Errorf("got %v %v after %d calls", cs, err, c.Usage().Calls)
	}
}

func TestRates(t *testing.T) {
	if p, r, f1 := Rates(nil); p != nil || r != nil || f1 != nil {
		t.Error("no facts have a rate")
	}
	p, r, f1 := Rates([]Comparison{{Hyp: "x", Result: Added}})
	if *p != 0 || r != nil || f1 != nil {
		t.Error("a reference without facts has a recall")
	}
	_, _, f1 = Rates([]Comparison{
		{Ref: "a", Hyp: "a", Result: Match}, {Ref: "b", Hyp: "b", Result: Match},
		{Ref: "c", Result: Missing}, {Ref: "d", Result: Missing},
	})
	if math.Abs(*f1-2.0/3) > 1e-9 { // precision 1, recall 0.5
		t.Errorf("F1 = %v", *f1)
	}
}

func TestParseFactsRejects(t *testing.T) {
	for _, r := range [][2]string{
		{`"scope":null,`, ``},
		{`"scope"`, `"scopes"`},
		{`"scope":null`, `"scope":null,"x":1`},
		{`"percent"`, `"%"`},
		{`"error rate"`, `""`},
		{`null`, `"some"`},
		{`"payment API"`, `""`},
		{`"detected at 14:09"`, `" "`},
		{`12`, `"12"`},
		{`"of"`, `"off"`},
	} {
		if _, err := ParseFacts([]byte(strings.Replace(pool, r[0], r[1], 1))); err == nil {
			t.Errorf("%s -> %s: no error", r[0], r[1])
		}
	}
}
