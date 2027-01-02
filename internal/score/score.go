// Package score runs every metric on the cases.
package score

import (
	"context"
	"sync"

	"github.com/jedipunkz/vaporator/internal/facts"
	"github.com/jedipunkz/vaporator/internal/input"
	"github.com/jedipunkz/vaporator/internal/llm"
	"github.com/jedipunkz/vaporator/internal/metrics"
	"github.com/jedipunkz/vaporator/internal/spice"
)

// RougeBeta weights precision and recall equally, like rouge-score.
const RougeBeta = 1.0

// Value is a score, or the reason why there is none.
type Value struct {
	Score  *float64 `json:"score"`
	Max    float64  `json:"max"`
	Reason string   `json:"reason,omitempty"`
}

func some(v, limit float64) Value             { return Value{Score: &v, Max: limit} }
func none(reason string, limit float64) Value { return Value{Max: limit, Reason: reason} }

// Names is the order of Result.Metrics.
var Names = [...]string{"BLEU", "ROUGE-L", "METEOR", "CIDEr-D", "SPICE-LLM", "BERTScore"}

// Result has everything that is known about one case.
type Result struct {
	ID        string
	Language  metrics.Language   // how the texts were split into words
	Facts     []facts.Comparison // nil when the facts could not be compared
	Precision Value
	Recall    Value
	FactF1    Value
	Metrics   [len(Names)]Value
}

// Scorer holds what the metrics need. LLM and Embedder can be nil, which turns
// off the metrics that use them.
type Scorer struct {
	Tokenizer *metrics.Tokenizer
	LLM       *llm.Client
	SPICE     bool // also ask the LLM for the graphs of SPICE-LLM
	Embedder  *metrics.Embedder
}

// Run scores the cases at the same time. The weights of CIDEr-D come from
// corpus, which are trusted texts. done gets the
// number of finished cases after each one, and is never called twice at once.
func (s *Scorer) Run(ctx context.Context, cases []input.Case, corpus []string, done func(n int)) ([]Result, error) {
	// A text that is there twice would count twice in the weights, for example
	// when several models summarize the same incident.
	var refs [][][]string
	seen := map[string]bool{}
	for _, text := range corpus {
		if !seen[text] {
			seen[text] = true
			refs = append(refs, [][]string{metrics.Surfaces(s.Tokenizer.Tokenize(text, metrics.Detect(text)))})
		}
	}
	r := run{
		Scorer: s, cider: metrics.NewCIDEr(refs),
		facts: memo[*facts.Facts]{m: map[string]*entry[*facts.Facts]{}},
		graph: memo[*spice.Graph]{m: map[string]*entry[*spice.Graph]{}},
		vecs:  memo[[][]float32]{m: map[string]*entry[[][]float32]{}},
	}
	out := make([]Result, len(cases))
	var mu sync.Mutex
	finished := 0
	var wg sync.WaitGroup
	for i, c := range cases {
		wg.Go(func() {
			out[i] = r.score(ctx, c)
			if ctx.Err() == nil {
				mu.Lock()
				defer mu.Unlock()
				finished++
				done(finished)
			}
		})
	}
	wg.Wait()
	return out, ctx.Err()
}

type run struct {
	*Scorer
	cider *metrics.CIDEr
	// The same text gets the same facts in every case, and costs once.
	facts memo[*facts.Facts]
	graph memo[*spice.Graph]
	vecs  memo[[][]float32]
	bert  sync.Mutex // one inference at a time, as each one uses all cores
}

func (r *run) score(ctx context.Context, c input.Case) Result {
	lang := metrics.Detect(c.Ref, c.Hyp)
	res := Result{ID: c.ID, Language: lang}
	hyp, ref := r.Tokenizer.Tokenize(c.Hyp, lang), r.Tokenizer.Tokenize(c.Ref, lang)
	h, rs := metrics.Surfaces(hyp), [][]string{metrics.Surfaces(ref)}
	res.Metrics[0] = some(metrics.BLEU(h, rs), 1)
	res.Metrics[1] = some(metrics.ROUGEL(h, rs, RougeBeta), 1)
	res.Metrics[2] = some(metrics.METEOR(hyp, [][]metrics.Token{ref}), 1)
	if r.cider.Docs() < 2 {
		res.Metrics[3] = none("needs 2 or more different reference texts (see --corpus)", 10)
	} else {
		res.Metrics[3] = some(r.cider.Score(h, rs), 10)
	}

	var wg sync.WaitGroup
	wg.Go(func() { r.compareFacts(ctx, c, &res) })
	wg.Go(func() { res.Metrics[4] = r.spice(ctx, c, lang) })
	wg.Go(func() { res.Metrics[5] = r.bertScore(ctx, c) })
	wg.Wait()
	return res
}

const noLLM = "turned off by --no-llm"

func (r *run) compareFacts(ctx context.Context, c input.Case, res *Result) {
	fail := func(reason string) {
		res.Precision, res.Recall, res.FactF1 = none(reason, 1), none(reason, 1), none(reason, 1)
	}
	if r.LLM == nil {
		fail(noLLM)
		return
	}
	extract := func(text string) (*facts.Facts, error) {
		return r.facts.get(text, func() (*facts.Facts, error) { return facts.Extract(ctx, r.LLM, text) })
	}
	ref, hyp, err := both(
		func() (*facts.Facts, error) {
			if c.RefFacts != nil {
				return c.RefFacts, nil
			}
			return extract(c.Ref)
		},
		func() (*facts.Facts, error) { return extract(c.Hyp) })
	if err != nil {
		fail(err.Error())
		return
	}
	cs, err := facts.Compare(ctx, r.LLM, c.Ref, c.Hyp, *ref, *hyp)
	if err != nil {
		fail(err.Error())
		return
	}
	res.Facts = cs
	if cs == nil { // compared, but neither text has facts
		res.Facts = []facts.Comparison{}
	}
	rate := func(v *float64, reason string) Value {
		if v == nil {
			return none(reason, 1)
		}
		return some(*v, 1)
	}
	precision, recall, f1 := facts.Rates(cs)
	res.Precision = rate(precision, "no facts in the generated text")
	res.Recall = rate(recall, "no facts in the trusted text")
	res.FactF1 = rate(f1, "one of the texts has no facts")
}

func (r *run) spice(ctx context.Context, c input.Case, lang metrics.Language) Value {
	if r.LLM == nil {
		return none(noLLM, 1)
	}
	if !r.SPICE {
		return none("turned off (see --spice)", 1)
	}
	extract := func(text string) func() (*spice.Graph, error) {
		return func() (*spice.Graph, error) {
			return r.graph.get(text, func() (*spice.Graph, error) { return spice.Extract(ctx, r.LLM, text) })
		}
	}
	ref, hyp, err := both(extract(c.Ref), extract(c.Hyp))
	if err != nil {
		return none(err.Error(), 1)
	}
	f1, ok := spice.Score(r.Tokenizer, lang, *hyp, *ref)
	if !ok {
		return none("no objects in either text", 1)
	}
	return some(f1, 1)
}

func (r *run) bertScore(ctx context.Context, c input.Case) Value {
	if r.Embedder == nil {
		return none("no model (see --bert-dir)", 1)
	}
	embed := func(text string) func() ([][]float32, error) {
		return func() ([][]float32, error) {
			return r.vecs.get(text, func() ([][]float32, error) {
				r.bert.Lock()
				defer r.bert.Unlock()
				return r.Embedder.Embed(ctx, text)
			})
		}
	}
	ref, hyp, err := both(embed(c.Ref), embed(c.Hyp))
	if err != nil {
		return none(err.Error(), 1)
	}
	return some(metrics.BERTScore(hyp, ref), 1)
}

// both runs f and g at the same time.
func both[T any](f, g func() (T, error)) (a, b T, err error) {
	var errA, errB error
	var wg sync.WaitGroup
	wg.Go(func() { a, errA = f() })
	b, errB = g()
	wg.Wait()
	if errA != nil {
		return a, b, errA
	}
	return a, b, errB
}

// memo calls a function once per text, also when callers come at the same time.
type memo[T any] struct {
	mu sync.Mutex
	m  map[string]*entry[T]
}

type entry[T any] struct {
	once sync.Once
	v    T
	err  error
}

func (m *memo[T]) get(text string, f func() (T, error)) (T, error) {
	m.mu.Lock()
	e := m.m[text]
	if e == nil {
		e = &entry[T]{}
		m.m[text] = e
	}
	m.mu.Unlock()
	e.once.Do(func() { e.v, e.err = f() })
	return e.v, e.err
}
