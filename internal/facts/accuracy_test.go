package facts_test

import (
	"context"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/jedipunkz/vaporator/internal/facts"
	"github.com/jedipunkz/vaporator/internal/input"
	"github.com/jedipunkz/vaporator/internal/llm"
)

// TestAccuracy measures the comparison with a real LLM. The part of the id
// after the slash says what is wrong with the generated text: nothing
// (paraphrase), a contradiction (wrong) or a fact left out (missing).
func TestAccuracy(t *testing.T) {
	bin := os.Getenv("VAPORATOR_EVAL_CLAUDE")
	if bin == "" {
		t.Skip("set VAPORATOR_EVAL_CLAUDE to the path of the claude command")
	}
	runs := 1
	if s := os.Getenv("VAPORATOR_EVAL_RUNS"); s != "" {
		var err error
		if runs, err = strconv.Atoi(s); err != nil || runs < 1 {
			t.Fatalf("VAPORATOR_EVAL_RUNS is %q, want a positive number", s)
		}
	}
	ctx := t.Context()
	b, err := llm.NewCLI(ctx, bin, "claude-opus-5-6")
	if err != nil {
		t.Fatal(err)
	}
	client := llm.NewClient(b, 8)
	t.Cleanup(func() { t.Logf("usage %+v", client.Usage()) })
	for _, file := range []string{"cases.jsonl", "long.jsonl", "english.jsonl"} {
		t.Run(file, func(t *testing.T) {
			t.Parallel()
			cases, err := input.Cases("../../testdata/"+file, nil)
			if err != nil {
				t.Fatal(err)
			}
			got := make([][]string, len(cases)) // case, run
			var wg sync.WaitGroup
			for i := range got {
				got[i] = make([]string, runs)
			}
			for run := range runs {
				refs := map[string]func() (*facts.Facts, error){}
				for i, c := range cases {
					if refs[c.Ref] == nil {
						refs[c.Ref] = sync.OnceValues(func() (*facts.Facts, error) { return facts.Extract(ctx, client, c.Ref) })
					}
					ref := refs[c.Ref]
					wg.Go(func() { got[i][run] = kind(ctx, client, c, ref) })
				}
			}
			wg.Wait()
			right, unstable := 0, 0
			for i, c := range cases {
				_, want, _ := strings.Cut(c.ID, "/")
				want, _, _ = strings.Cut(want, "-")
				same := true
				for _, g := range got[i] {
					if g == want {
						right++
					}
					same = same && g == got[i][0]
				}
				if !same {
					unstable++
				}
				t.Logf("%-28s %v", c.ID, got[i])
			}
			t.Logf("%s: %d of %d right, %d of %d cases changed between runs", file, right, len(cases)*runs, unstable, len(cases))
		})
	}
}

// kind names the worst difference in the words of the ids.
func kind(ctx context.Context, client *llm.Client, c input.Case, ref func() (*facts.Facts, error)) string {
	r, err := ref()
	if err != nil {
		return err.Error()
	}
	h, err := facts.Extract(ctx, client, c.Hyp)
	if err != nil {
		return err.Error()
	}
	cs, err := facts.Compare(ctx, client, c.Ref, c.Hyp, *r, *h)
	if err != nil {
		return err.Error()
	}
	worst := "paraphrase"
	for _, x := range cs {
		switch x.Result {
		case facts.Contradiction:
			return "wrong"
		case facts.Missing:
			worst = "missing"
		}
	}
	return worst
}
