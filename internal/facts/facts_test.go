package facts

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/jedipunkz/vaporator/internal/llm"
)

const pool = `{"target":"payment API","cause":"pool exhausted","scope":null,"values":[{"of":"error rate","value":12,"unit":"percent"}],"action":"raised the limit","recovered":true,"others":["detected at 14:09"]}`

// The texts that the facts are checked against. Only the quotes depend on them.
const (
	refText = "The trusted text."
	hypText = "The generated text."
)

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
	const paired = `{"id":"r1","result":"RESULT","counterpart":"h1","quote":"generated"},{"id":"h1","result":"RESULT","counterpart":"r1","quote":"trusted"}`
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
		{"no word on recovery", "true", "null", `{"id":"r5","result":"absent","counterpart":"","quote":""}`, Counts{Match: 5, Missing: 1}, 1, 5.0 / 6},
		{"recovery overlooked", "true", "null", `{"id":"r5","result":"match","counterpart":"","quote":"generated"}`, Counts{Match: 6}, 1, 1},
		{"scope added", `"scope":null`, `"scope":"all"`, `{"id":"h3","result":"absent","counterpart":"","quote":""}`, Counts{Match: 6, Added: 1}, 6.0 / 7, 1},
		{"scope overlooked", `"scope":null`, `"scope":"all"`, `{"id":"h3","result":"match","counterpart":"","quote":"trusted"}`, Counts{Match: 7}, 1, 1},
		{"paraphrase", "payment API", "API for payments", strings.ReplaceAll(paired, "RESULT", "match"), Counts{Match: 6}, 1, 1},
		{"other target", "payment API", "login API", strings.ReplaceAll(paired, "RESULT", "contradiction"), Counts{Match: 5, Contradiction: 1}, 5.0 / 6, 5.0 / 6},
		{
			"same number of another thing", "error rate", "affected users",
			`{"id":"r3","result":"absent","counterpart":"","quote":""},{"id":"h3","result":"absent","counterpart":"","quote":""}`,
			Counts{Match: 5, Missing: 1, Added: 1}, 5.0 / 6, 5.0 / 6,
		},
		{
			"extracted from one text only, but both say it", `,"others":["detected at 14:09"]`, `,"others":[]`,
			`{"id":"r6","result":"match","counterpart":"","quote":"generated"}`, Counts{Match: 6}, 1, 1,
		},
		{
			"a contradiction stays when the sides disagree", "payment API", "login API",
			`{"id":"r1","result":"match","counterpart":"h1","quote":"generated"},{"id":"h1","result":"contradiction","counterpart":"r1","quote":"trusted"}`,
			Counts{Match: 6, Contradiction: 1}, 5.0 / 6, 1,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := llm.NewClient(answer{t, tt.judgments}, 1)
			cs, err := Compare(t.Context(), c, refText, hypText, parse(t, pool), parse(t, strings.Replace(pool, tt.old, tt.by, 1)))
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
		b := &recorder{answer: answer{t, `{"id":"r1","result":"absent","counterpart":"","quote":""}`}}
		cs, err := Compare(t.Context(), llm.NewClient(b, 1), refText, hypText, one, parse(t, none))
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
	r1 := `{"id":"r1","result":"match","counterpart":"","quote":"generated"}`
	for _, judgments := range []string{r1, r1 + "," + r1, r1 + `,{"id":"h9","result":"match","counterpart":"","quote":"trusted"}`, r1 + `,{"id":"h1","result":"unsure","counterpart":"","quote":"trusted"}`} {
		c := llm.NewClient(answer{t, judgments}, 1)
		_, err := Compare(t.Context(), c, refText, hypText, parse(t, pool), parse(t, strings.Replace(pool, "payment", "login", 1)))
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

	r1 := `{"id":"r1","result":"match","counterpart":"h1","quote":"generated"}`
	c = llm.NewClient(&answers{`{"judgments":[` + r1 + `]}`, `{"judgments":[` + r1 + `,{"id":"h1","result":"match","counterpart":"r1","quote":"trusted"}]}`}, 1)
	cs, err := Compare(t.Context(), c, refText, hypText, parse(t, pool), parse(t, strings.Replace(pool, "payment API", "API for payments", 1)))
	if err != nil || Count(cs) != (Counts{Match: 6}) || c.Usage().Calls != 2 {
		t.Errorf("got %v %v after %d calls", cs, err, c.Usage().Calls)
	}
}

func TestQuotes(t *testing.T) {
	refs, hyps := parse(t, pool), parse(t, strings.Replace(pool, "payment API", "login API", 1))
	judgments := func(result, hypQuote, refQuote string) string {
		return fmt.Sprintf(`{"judgments":[{"id":"r1","result":%q,"counterpart":"h1","quote":%q},{"id":"h1","result":%[1]q,"counterpart":"r1","quote":%[3]q}]}`, result, hypQuote, refQuote)
	}

	// Width, case, spaces and punctuation may differ.
	good := judgments("contradiction", "the GENERATED\uff54ext", "The trusted  text")
	for _, bad := range []string{
		judgments("contradiction", "", "trusted"),
		judgments("match", "generated", " \u3002"),
		judgments("contradiction", "trusted", "trusted"), // from the wrong text
		judgments("match", "The ... text", "trusted"),
	} {
		c := llm.NewClient(&answers{bad, good}, 1)
		cs, err := Compare(t.Context(), c, refText, hypText, refs, hyps)
		if err != nil {
			t.Fatal(err)
		}
		if got, want := cs[0], (Comparison{"target", "payment API", "login API", Contradiction, "The trusted  text", "the GENERATED\uff54ext", 1}); got != want {
			t.Errorf("got %+v, want %+v", got, want)
		}
		if cs[1].RefQuote != "" || cs[1].HypQuote != "" || c.Usage().Calls != 2 {
			t.Errorf("code quotes in %+v, or %d calls", cs[1], c.Usage().Calls)
		}

		// A quote that stays wrong is an error and not a result.
		c = llm.NewClient(&answers{bad, bad, bad}, 1)
		cs, err = Compare(t.Context(), c, refText, hypText, refs, hyps)
		if _, ok := errors.AsType[*llm.SchemaError](err); !ok || cs != nil {
			t.Errorf("got %v %v, want a SchemaError", cs, err)
		}
	}

	// An absent fact has nothing to quote.
	c := llm.NewClient(&answers{judgments("absent", "made up", "")}, 1)
	cs, err := Compare(t.Context(), c, refText, hypText, refs, hyps)
	if err != nil || cs[0].Result != Missing || cs[0].HypQuote != "" {
		t.Errorf("got %+v %v", cs, err)
	}
}

func TestFindings(t *testing.T) {
	yes, no := true, false
	others := func(s ...string) Facts { return Facts{Others: s} }
	wrong := func(id, counterpart string) string {
		quote := "generated"
		if id[0] == 'h' {
			quote = "trusted"
		}
		return fmt.Sprintf(`{"id":%q,"result":"contradiction","counterpart":%q,"quote":%q}`, id, counterpart, quote)
	}
	absent := func(id string) string {
		return fmt.Sprintf(`{"id":%q,"result":"absent","counterpart":"","quote":""}`, id)
	}
	for _, tt := range []struct {
		name      string
		ref, hyp  Facts
		judgments []string
		rows      int // contradictions that are listed
		want      int // and counted
	}{
		{"both name each other", others("a"), others("b"), []string{wrong("r1", "h1"), wrong("h1", "r1")}, 1, 1},
		{"only the trusted one names the other", others("a"), others("b"), []string{wrong("r1", "h1"), wrong("h1", "")}, 1, 1},
		{"only the generated one names the other", others("a"), others("b"), []string{wrong("r1", ""), wrong("h1", "r1")}, 2, 1},
		{"no names", others("a"), others("b"), []string{wrong("r1", ""), wrong("h1", "")}, 2, 2},
		{"two generated facts contradict one", others("a"), others("b", "c"), []string{wrong("r1", "h1"), wrong("h1", "r1"), wrong("h2", "r1")}, 2, 1},
		{"two trusted facts contradict one", others("a", "b"), others("c"), []string{wrong("r1", "h1"), wrong("r2", "h1"), wrong("h1", "r1")}, 2, 1},
		{"two pairs", others("a", "b"), others("c", "d"), []string{wrong("r1", "h1"), wrong("h1", "r1"), wrong("r2", "h2"), wrong("h2", "r2")}, 2, 2},
		{"different facts next to a pair", others("a", "b"), others("c"), []string{wrong("r1", "h1"), wrong("h1", "r1"), wrong("r2", "")}, 2, 2},
		{"a chain does not merge pairs", others("a", "b"), others("c", "d"), []string{wrong("r1", "h1"), wrong("h1", "r2"), wrong("r2", "h2"), wrong("h2", "r2")}, 2, 2},
		{"a chain does not merge through a fact that joined", others("a", "b"), others("c", "d"), []string{wrong("r1", "h1"), wrong("h1", "r1"), wrong("r2", "h1"), wrong("h2", "r2")}, 3, 2},
		{"unknown ids connect nothing", others("a"), others("b", "c"), []string{absent("r1"), wrong("h1", "r9"), wrong("h2", "r9")}, 2, 2},
		{"ids of the same text connect nothing", others("a"), others("b", "c"), []string{absent("r1"), wrong("h1", "h2"), wrong("h2", "h1")}, 2, 2},
		{"generated fact contradicts a field that code compared", Facts{Recovered: &yes}, Facts{Recovered: &no, Others: []string{"b"}}, []string{wrong("h2", "r1")}, 2, 1},
		{"trusted fact contradicts a field that code compared", Facts{Recovered: &no, Others: []string{"a"}}, Facts{Recovered: &yes}, []string{wrong("r2", "h1")}, 2, 1},
		{"other error next to a field that code compared", Facts{Recovered: &yes}, Facts{Recovered: &no, Others: []string{"b"}}, []string{wrong("h2", "")}, 2, 2},
		{"two facts contradict a fact that matches", Facts{Recovered: &yes}, Facts{Recovered: &yes, Others: []string{"b", "c"}}, []string{wrong("h2", "r1"), wrong("h3", "r1")}, 2, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := llm.NewClient(answer{t, strings.Join(tt.judgments, ",")}, 1)
			cs, err := Compare(t.Context(), c, refText, hypText, tt.ref, tt.hyp)
			if err != nil {
				t.Fatal(err)
			}
			rows, refs, hyps := 0, 0, 0
			for _, c := range cs {
				if c.Result == Contradiction {
					rows++
				}
				if (c.Result == Contradiction) != (c.Finding != 0) {
					t.Errorf("wrong finding in %+v", c)
				}
				if c.Ref != nil {
					refs++
				}
				if c.Hyp != nil {
					hyps++
				}
			}
			if got := Count(cs).Contradiction; rows != tt.rows || got != tt.want {
				t.Errorf("%d rows and %d findings, want %d and %d: %+v", rows, got, tt.rows, tt.want, cs)
			}
			// The rates still see every fact.
			if r, h := len(tt.ref.items("r")), len(tt.hyp.items("h")); refs != r || hyps != h {
				t.Errorf("%d and %d facts are listed, want %d and %d", refs, hyps, r, h)
			}
		})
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
