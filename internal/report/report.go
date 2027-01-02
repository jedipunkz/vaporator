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
	"unicode/utf8"

	"github.com/jedipunkz/vaporator/internal/facts"
	"github.com/jedipunkz/vaporator/internal/llm"
	"github.com/jedipunkz/vaporator/internal/metrics"
	"github.com/jedipunkz/vaporator/internal/score"
)

// Config is what somebody needs to get the same scores again.
type Config struct {
	Backend        string    `json:"backend"` // none with --no-llm
	BackendVersion string    `json:"backend_version,omitempty"`
	Model          string    `json:"model,omitempty"`
	BERTDir        string    `json:"bert_dir,omitempty"`
	Corpus         string    `json:"corpus,omitempty"`
	Dictionary     string    `json:"dictionary"` // for Japanese
	Stemmer        string    `json:"stemmer"`    // for English
	RougeBeta      float64   `json:"rouge_beta"`
	MinRecall      float64   `json:"min_recall"`
	MinPrecision   float64   `json:"min_precision"`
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

// column is a rate of the facts or a metric, with its values in the order of the cases.
type column struct {
	name   string
	values []score.Value
}

func columns(rs []score.Result) []column {
	out := []column{{name: "Precision"}, {name: "Recall"}, {name: "FactF1"}}
	for _, n := range score.Names {
		out = append(out, column{name: n})
	}
	for _, r := range rs {
		for i, v := range append([]score.Value{r.Precision, r.Recall, r.FactF1}, r.Metrics[:]...) {
			out[i].values = append(out[i].values, v)
		}
	}
	return out
}

// total counts the facts of every case. contradicted is the number of cases with
// a contradiction, and failed of those whose facts could not be compared.
func total(rs []score.Result) (n facts.Counts, contradicted, failed int) {
	for _, r := range rs {
		c := facts.Count(r.Facts)
		n.Match += c.Match
		n.Contradiction += c.Contradiction
		n.Missing += c.Missing
		n.Added += c.Added
		if r.Facts == nil {
			failed++
		}
		if c.Contradiction > 0 {
			contradicted++
		}
	}
	return n, contradicted, failed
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
	type result struct {
		ID        string                 `json:"id,omitempty"`
		Language  metrics.Language       `json:"language"`
		Counts    *facts.Counts          `json:"counts"` // null when the facts could not be compared
		Precision score.Value            `json:"precision"`
		Recall    score.Value            `json:"recall"`
		FactF1    score.Value            `json:"fact_f1"`
		Facts     []facts.Comparison     `json:"facts"`
		Metrics   map[string]score.Value `json:"metrics"`
	}
	out := struct {
		Config  Config   `json:"config"`
		Result  Outcome  `json:"result"`
		Cases   []result `json:"cases"`
		Summary struct {
			Counts       facts.Counts     `json:"counts"`
			Contradicted int              `json:"contradicted"`
			NotCompared  int              `json:"not_compared"`
			Metrics      map[string]Stats `json:"metrics"`
		} `json:"summary"`
	}{Config: cfg, Result: Judge(cfg, rs)}
	for _, r := range rs {
		c := result{
			ID: r.ID, Language: r.Language, Precision: r.Precision, Recall: r.Recall, FactF1: r.FactF1,
			Facts: r.Facts, Metrics: map[string]score.Value{},
		}
		if r.Facts != nil {
			c.Counts = new(facts.Count(r.Facts))
		}
		for i, v := range r.Metrics {
			c.Metrics[key(score.Names[i])] = v
		}
		out.Cases = append(out.Cases, c)
	}
	out.Summary.Counts, out.Summary.Contradicted, out.Summary.NotCompared = total(rs)
	out.Summary.Metrics = map[string]Stats{}
	for _, c := range columns(rs) {
		out.Summary.Metrics[key(c.name)] = stats(c.values)
	}
	e := json.NewEncoder(w)
	e.SetEscapeHTML(false)
	e.SetIndent("", "  ")
	return e.Encode(out)
}

// Table prints one section per question: why the exit code is what it is, what
// the facts say, which differ, how close the texts are, what is not available
// and how the scores were made.
func Table(w io.Writer, cfg Config, rs []score.Result) error {
	var b strings.Builder
	outcome(&b, Judge(cfg, rs))
	cols := columns(rs)
	rates, metrics := cols[:3], cols[3:]

	n, contradicted, failed := total(rs)
	if failed < len(rs) {
		rows := [][]string{{"", "match", "contradiction", "missing", "added", "precision", "recall", "F1"}}
		for i, r := range rs {
			counts := []string{"N/A", "N/A", "N/A", "N/A"}
			if r.Facts != nil {
				counts = countCells(facts.Count(r.Facts))
			}
			rows = append(rows, slices.Concat([]string{oneLine(r.ID)}, counts, scoreCells(rates, i)))
		}
		if len(rs) > 1 {
			rows = append(rows, slices.Concat([]string{"total"}, countCells(n), make([]string, len(rates))))
			// F1 can be higher for a case with a wrong fact than for one that only
			// leaves facts out, so this comes before the statistics.
			rows = append(rows, slices.Concat([]string{"contradicted", "", fmt.Sprintf("%d/%d", contradicted, len(rs)-failed)}, make([]string, 2+len(rates))))
			rows = append(rows, statRows(rates, 4)...)
		}
		section(&b, "Facts", rows)
	}
	differences(&b, rs)

	rows := [][]string{{""}}
	for _, c := range metrics {
		rows[0] = append(rows[0], c.name)
	}
	for i, r := range rs {
		rows = append(rows, append([]string{oneLine(r.ID)}, scoreCells(metrics, i)...))
	}
	if len(rs) > 1 {
		rows = append(rows, statRows(metrics, 0)...)
	}
	section(&b, "Similarity (does not affect the exit code)", rows)
	notAvailable(&b, rs)

	if cfg.Backend != "none" {
		fmt.Fprintf(&b, "Run\n  backend  %s, %s\n  model    %s\n  usage    %d calls, %d input tokens, %d output tokens\n\n",
			cfg.Backend, cfg.BackendVersion, cfg.Model, cfg.Usage.Calls, cfg.Usage.Input, cfg.Usage.Output)
	}
	_, err := io.WriteString(w, strings.TrimSuffix(b.String(), "\n"))
	return err
}

// section prints rows with the first column on the left and numbers on the
// right. A single pair of texts has no id, so its first column is empty.
func section(b *strings.Builder, title string, rows [][]string) {
	widths := make([]int, len(rows[0]))
	for _, row := range rows {
		for i, cell := range row {
			widths[i] = max(widths[i], utf8.RuneCountInString(cell))
		}
	}
	fmt.Fprintf(b, "%s\n", title)
	for _, row := range rows {
		var line strings.Builder
		if widths[0] > 0 {
			fmt.Fprintf(&line, "  %-*s", widths[0], row[0])
		}
		for i, cell := range row[1:] {
			fmt.Fprintf(&line, "  %*s", widths[i+1], cell)
		}
		fmt.Fprintf(b, "%s\n", strings.TrimRight(line.String(), " "))
	}
	b.WriteString("\n")
}

func countCells(n facts.Counts) []string {
	return []string{strconv.Itoa(n.Match), strconv.Itoa(n.Contradiction), strconv.Itoa(n.Missing), strconv.Itoa(n.Added)}
}

func scoreCells(cols []column, i int) []string {
	var out []string
	for _, c := range cols {
		out = append(out, number(c.values[i].Score))
	}
	return out
}

// statRows sums up the columns. skip is the number of empty cells before them.
func statRows(cols []column, skip int) [][]string {
	rows := [][]string{{"mean"}, {"median"}, {"stdev"}, {"scored"}}
	for i := range rows {
		rows[i] = append(rows[i], make([]string, skip)...)
	}
	for _, c := range cols {
		s := stats(c.values)
		for i, cell := range []string{number(s.Mean), number(s.Median), number(s.Stdev), fmt.Sprintf("%d/%d", s.Scored, len(c.values))} {
			rows[i] = append(rows[i], cell)
		}
	}
	return rows
}

// differences prints the facts that do not match, contradictions first.
func differences(b *strings.Builder, rs []score.Result) {
	var out strings.Builder
	for _, r := range rs {
		id := ""
		if r.ID != "" {
			id = "[" + oneLine(r.ID) + "] "
		}
		for _, result := range []facts.Result{facts.Contradiction, facts.Missing, facts.Added} {
			fs := slices.Clone(r.Facts)
			// Contradictions of one finding count once, so they are shown together.
			slices.SortStableFunc(fs, func(a, b facts.Comparison) int { return a.Finding - b.Finding })
			last := 0
			for _, f := range fs {
				if f.Result != result {
					continue
				}
				same := ""
				if f.Finding != 0 && f.Finding == last {
					same = " (same finding)"
				}
				last = f.Finding
				fmt.Fprintf(&out, "  %s%s: %s%s\n", id, f.Result, f.Field, same)
				var rows [][2]string
				if f.Ref != nil {
					rows = append(rows, [2]string{"ref", text(f.Ref)})
				}
				if f.Hyp != nil {
					rows = append(rows, [2]string{"hyp", text(f.Hyp)})
				}
				// Only a contradiction has quotes here. They show what a fact
				// contradicts, also if the other text has no such fact.
				width := 3
				if f.RefQuote != "" {
					rows, width = append(rows, [2]string{"ref quote", text(f.RefQuote)}), 9
				}
				if f.HypQuote != "" {
					rows, width = append(rows, [2]string{"hyp quote", text(f.HypQuote)}), 9
				}
				for _, row := range rows {
					fmt.Fprintf(&out, "    %-*s  %s\n", width, row[0], row[1])
				}
			}
		}
	}
	if out.Len() > 0 {
		fmt.Fprintf(b, "Differences\n%s\n", out.String())
	}
}

// notAvailable prints each reason once, with the cases if it is not all of them.
func notAvailable(b *strings.Builder, rs []score.Result) {
	type key struct{ name, reason string }
	var order []key
	ids := map[key][]string{}
	add := func(id, name string, v score.Value) {
		if v.Score != nil {
			return
		}
		k := key{name, oneLine(v.Reason)}
		if ids[k] == nil {
			order = append(order, k)
		}
		ids[k] = append(ids[k], oneLine(id))
	}
	for _, r := range rs {
		if r.Facts == nil {
			add(r.ID, "Facts", r.FactF1)
		} else {
			add(r.ID, "Precision", r.Precision)
			add(r.ID, "Recall", r.Recall)
			add(r.ID, "F1", r.FactF1)
		}
		for i, v := range r.Metrics {
			add(r.ID, score.Names[i], v)
		}
	}
	if len(order) == 0 {
		return
	}
	b.WriteString("Not available\n")
	for _, k := range order {
		fmt.Fprintf(b, "  %-9s  %s", k.name, k.reason)
		if len(ids[k]) < len(rs) {
			fmt.Fprintf(b, " [%s]", strings.Join(ids[k], ", "))
		}
		b.WriteString("\n")
	}
	b.WriteString("\n")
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
