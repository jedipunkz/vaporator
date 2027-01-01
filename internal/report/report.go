// Package report sums up the results and prints them.
package report

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/jedipunkz/vaporator/internal/facts"
	"github.com/jedipunkz/vaporator/internal/llm"
	"github.com/jedipunkz/vaporator/internal/score"
)

// Config is what somebody needs to get the same scores again.
type Config struct {
	Backend        string    `json:"backend"` // none with --no-llm
	BackendVersion string    `json:"backend_version,omitempty"`
	Model          string    `json:"model,omitempty"`
	BERTDir        string    `json:"bert_dir,omitempty"`
	Corpus         string    `json:"corpus,omitempty"`
	Dictionary     string    `json:"dictionary"`
	RougeBeta      float64   `json:"rouge_beta"`
	Usage          llm.Usage `json:"usage"`
}

// Stats sums up one metric over the cases that have a score.
type Stats struct {
	Mean   *float64 `json:"mean"`
	Median *float64 `json:"median"`
	Stdev  *float64 `json:"stdev"` // of a sample (n-1), so it needs two scores
	Scored int      `json:"scored"`
}

func stats(vs []score.Value) Stats {
	var xs []float64
	for _, v := range vs {
		if v.Score != nil {
			xs = append(xs, *v.Score)
		}
	}
	n := len(xs)
	if n == 0 {
		return Stats{}
	}
	slices.Sort(xs)
	var sum float64
	for _, x := range xs {
		sum += x
	}
	mean, median := sum/float64(n), (xs[(n-1)/2]+xs[n/2])/2
	s := Stats{Mean: &mean, Median: &median, Scored: n}
	if n > 1 {
		var sq float64
		for _, x := range xs {
			sq += (x - mean) * (x - mean)
		}
		stdev := math.Sqrt(sq / float64(n-1))
		s.Stdev = &stdev
	}
	return s
}

// column is FactF1 or a metric, with its values in the order of the cases.
type column struct {
	name   string
	values []score.Value
}

func columns(rs []score.Result) []column {
	out := make([]column, 1+len(score.Names))
	out[0].name = "FactF1"
	for i, n := range score.Names {
		out[i+1].name = n
	}
	for _, r := range rs {
		out[0].values = append(out[0].values, r.FactF1)
		for i, v := range r.Metrics {
			out[i+1].values = append(out[i+1].values, v)
		}
	}
	return out
}

func count(rs []score.Result) map[facts.Verdict]int {
	out := map[facts.Verdict]int{facts.Pass: 0, facts.Review: 0, facts.Fail: 0, facts.Unknown: 0, facts.Skipped: 0}
	for _, r := range rs {
		out[r.Verdict]++
	}
	return out
}

// key turns a metric name into a JSON key, for example ROUGE-L into rouge_l.
func key(name string) string {
	if name == "FactF1" {
		return "fact_f1"
	}
	return strings.ToLower(strings.ReplaceAll(name, "-", "_"))
}

// JSON prints everything.
func JSON(w io.Writer, cfg Config, rs []score.Result) error {
	type comparison struct {
		Ref    any          `json:"ref"`
		Hyp    any          `json:"hyp"`
		Result facts.Result `json:"result"`
	}
	type result struct {
		ID      string                 `json:"id,omitempty"`
		Verdict facts.Verdict          `json:"verdict"`
		FactF1  score.Value            `json:"fact_f1"`
		Facts   map[string]comparison  `json:"facts"`
		Metrics map[string]score.Value `json:"metrics"`
	}
	out := struct {
		Config  Config   `json:"config"`
		Cases   []result `json:"cases"`
		Summary struct {
			Verdicts map[facts.Verdict]int `json:"verdicts"`
			Metrics  map[string]Stats      `json:"metrics"`
		} `json:"summary"`
	}{Config: cfg}
	for _, r := range rs {
		c := result{ID: r.ID, Verdict: r.Verdict, FactF1: r.FactF1, Metrics: map[string]score.Value{}}
		if r.Facts != nil {
			c.Facts = map[string]comparison{}
		}
		for _, f := range r.Facts {
			c.Facts[f.Field] = comparison{f.Ref, f.Hyp, f.Result}
		}
		for i, v := range r.Metrics {
			c.Metrics[key(score.Names[i])] = v
		}
		out.Cases = append(out.Cases, c)
	}
	out.Summary.Verdicts = count(rs)
	out.Summary.Metrics = map[string]Stats{}
	for _, c := range columns(rs) {
		out.Summary.Metrics[key(c.name)] = stats(c.values)
	}
	e := json.NewEncoder(w)
	e.SetEscapeHTML(false)
	e.SetIndent("", "  ")
	return e.Encode(out)
}

// Table prints the verdict and the facts that differ first, then the metrics.
func Table(w io.Writer, cfg Config, rs []score.Result) error {
	var b strings.Builder
	for _, r := range rs {
		if r.ID != "" {
			fmt.Fprintf(&b, "[%s] ", r.ID)
		}
		fmt.Fprintf(&b, "%s  FactF1 %s\n", r.Verdict, number(r.FactF1.Score))
		for _, f := range r.Facts {
			if f.Result != facts.Match && f.Result != facts.BothNull {
				fmt.Fprintf(&b, "  %-9s  %-13s  ref=%s  hyp=%s\n", f.Field, f.Result, text(f.Ref), text(f.Hyp))
			}
		}
		for i, v := range r.Metrics {
			fmt.Fprintf(&b, "  %s %s", score.Names[i], number(v.Score))
		}
		b.WriteString("\n")
		if r.FactF1.Score == nil {
			fmt.Fprintf(&b, "  N/A FactF1: %s\n", oneLine(r.FactF1.Reason))
		}
		for i, v := range r.Metrics {
			if v.Score == nil {
				fmt.Fprintf(&b, "  N/A %s: %s\n", score.Names[i], oneLine(v.Reason))
			}
		}
		b.WriteString("\n")
	}
	if len(rs) > 1 {
		n := count(rs)
		fmt.Fprintf(&b, "== 全体 (%d 件) ==\n", len(rs))
		fmt.Fprintf(&b, "PASS %d  REVIEW %d  FAIL %d  UNKNOWN %d  SKIPPED %d\n\n",
			n[facts.Pass], n[facts.Review], n[facts.Fail], n[facts.Unknown], n[facts.Skipped])
		// Japanese characters are two columns wide.
		b.WriteString("指標         平均  中央値  標準偏差  有効件数\n")
		for _, c := range columns(rs) {
			s := stats(c.values)
			fmt.Fprintf(&b, "%-9s  %6s  %6s  %8s  %8s\n", c.name,
				number(s.Mean), number(s.Median), number(s.Stdev), fmt.Sprintf("%d/%d", s.Scored, len(rs)))
		}
		b.WriteString("\n")
	}
	if cfg.Backend != "none" {
		fmt.Fprintf(&b, "backend %s, %s  model %s  calls %d  input tokens %d  output tokens %d\n",
			cfg.Backend, cfg.BackendVersion, cfg.Model, cfg.Usage.Calls, cfg.Usage.Input, cfg.Usage.Output)
	}
	_, err := io.WriteString(w, b.String())
	return err
}

func number(v *float64) string {
	if v == nil {
		return "N/A"
	}
	return fmt.Sprintf("%.3f", *v)
}

// text quotes strings, so that text from an LLM cannot send control characters
// to the terminal.
func text(v any) string {
	switch v := v.(type) {
	case nil:
		return "null"
	case string:
		return strconv.Quote(v)
	case float64:
		return strconv.FormatFloat(v, 'f', -1, 64)
	default:
		return fmt.Sprint(v)
	}
}

// oneLine keeps the first line of an error. The JSON output has all of it.
func oneLine(s string) string {
	s, _, _ = strings.Cut(s, "\n")
	q := strconv.Quote(s)
	return strings.ReplaceAll(q[1:len(q)-1], `\"`, `"`)
}
