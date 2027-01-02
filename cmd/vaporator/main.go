// vaporator scores texts that an LLM wrote against trusted texts.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"

	"github.com/anthropics/anthropic-sdk-go/v2"

	"github.com/jedipunkz/vaporator/internal/facts"
	"github.com/jedipunkz/vaporator/internal/input"
	"github.com/jedipunkz/vaporator/internal/llm"
	"github.com/jedipunkz/vaporator/internal/metrics"
	"github.com/jedipunkz/vaporator/internal/report"
	"github.com/jedipunkz/vaporator/internal/score"
)

// Exit codes. With several cases, the highest one wins.
const (
	exitOK    = 0 // neither of the below, or --no-llm
	exitFail  = 1 // a fact contradicts the trusted text, no fact matches, or a rate is under its --min flag
	exitError = 2 // an error, or the facts of a case could not be compared
)

// concurrency is how many LLM requests run at the same time.
const concurrency = 4

const usage = `usage:
  vaporator score --ref ref.txt --hyp hyp.txt [flags]
  vaporator score --input cases.jsonl [flags]

flags:
`

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	os.Exit(run(ctx, os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

type options struct {
	ref, hyp, input, corpus, format string
	model, backend, claudeBin       string
	bertDir                         string
	minRecall, minPrecision         float64
	noLLM, spice                    bool
}

func parse(args []string, stderr io.Writer) (options, error) {
	var o options
	fs := flag.NewFlagSet("vaporator score", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprint(stderr, usage)
		fs.PrintDefaults()
	}
	fs.StringVar(&o.ref, "ref", "", "`file` with the trusted text, - for stdin")
	fs.StringVar(&o.hyp, "hyp", "", "`file` with the generated text, - for stdin")
	fs.StringVar(&o.input, "input", "", "JSON Lines `file` with id, ref, hyp and optionally ref_facts, - for stdin")
	fs.StringVar(&o.corpus, "corpus", "", "JSON Lines `file` whose ref texts set the weights of CIDEr-D (default: the trusted texts of the input)")
	fs.StringVar(&o.format, "format", "table", "table or json")
	fs.StringVar(&o.model, "model", "claude-opus-5-6", "Claude model that extracts and compares facts")
	fs.StringVar(&o.backend, "backend", "api", "api or claude-cli")
	fs.StringVar(&o.claudeBin, "claude-bin", "claude", "`path` of the claude command, with --backend claude-cli")
	fs.StringVar(&o.bertDir, "bert-dir", "", "`directory` of the ONNX model for BERTScore")
	fs.Float64Var(&o.minRecall, "min-recall", 0, "exit with 1 if a generated text has less than this share (0 to 1) of the facts of the trusted text")
	fs.Float64Var(&o.minPrecision, "min-precision", 0, "exit with 1 if less than this share (0 to 1) of the facts of a generated text match")
	fs.BoolVar(&o.noLLM, "no-llm", false, "send nothing to an LLM: no facts and no SPICE-LLM")
	fs.BoolVar(&o.spice, "spice", false, "also compute SPICE-LLM, which needs one more LLM call for each text")
	if len(args) == 0 || args[0] != "score" {
		fs.Usage()
		if len(args) == 1 && (args[0] == "-h" || args[0] == "--help" || args[0] == "help") {
			return o, flag.ErrHelp
		}
		return o, errors.New("the command has to be score")
	}
	if err := fs.Parse(args[1:]); err != nil {
		return o, err
	}
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	switch {
	case fs.NArg() > 0:
		return o, fmt.Errorf("unexpected argument %q", fs.Arg(0))
	case o.input != "" && (o.ref != "" || o.hyp != ""):
		return o, errors.New("--input cannot be used with --ref or --hyp")
	case o.input == "" && (o.ref == "" || o.hyp == ""):
		return o, errors.New("give --input, or both --ref and --hyp")
	case o.format != "table" && o.format != "json":
		return o, fmt.Errorf("unknown --format %q", o.format)
	case o.backend != "api" && o.backend != "claude-cli":
		return o, fmt.Errorf("unknown --backend %q", o.backend)
	case o.noLLM && (set["model"] || set["backend"] || set["claude-bin"] || set["min-recall"] || set["min-precision"] || o.spice):
		return o, errors.New("--no-llm cannot be used with --model, --backend, --claude-bin, --min-recall, --min-precision or --spice")
	case !(o.minRecall >= 0 && o.minRecall <= 1): // also NaN
		return o, errors.New("--min-recall has to be from 0 to 1")
	case !(o.minPrecision >= 0 && o.minPrecision <= 1):
		return o, errors.New("--min-precision has to be from 0 to 1")
	case set["claude-bin"] && o.backend != "claude-cli":
		return o, errors.New("--claude-bin needs --backend claude-cli")
	}
	return o, nil
}

func run(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	o, err := parse(args, stderr)
	if errors.Is(err, flag.ErrHelp) {
		return exitOK
	}
	if err == nil {
		var code int
		if code, err = runScore(ctx, o, stdin, stdout, stderr); err == nil {
			return code
		}
	}
	fmt.Fprintln(stderr, "vaporator:", err)
	return exitError
}

func runScore(ctx context.Context, o options, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
	var cases []input.Case
	if o.input != "" {
		var err error
		if cases, err = input.Cases(o.input, stdin); err != nil {
			return 0, err
		}
	} else {
		c, err := input.Pair(o.ref, o.hyp, stdin)
		if err != nil {
			return 0, err
		}
		cases = []input.Case{c}
	}
	var corpus []string
	if o.corpus != "" {
		var err error
		if corpus, err = input.Corpus(o.corpus); err != nil {
			return 0, err
		}
	} else {
		for _, c := range cases {
			corpus = append(corpus, c.Ref)
		}
	}

	tok, err := metrics.NewTokenizer()
	if err != nil {
		return 0, err
	}
	s := score.Scorer{Tokenizer: tok, SPICE: o.spice}
	cfg := report.Config{
		Backend: "none", BERTDir: o.bertDir, Corpus: o.corpus,
		Dictionary: metrics.Dictionary, Stemmer: metrics.Stemmer, RougeBeta: score.RougeBeta,
	}
	if o.bertDir != "" {
		if s.Embedder, err = metrics.NewEmbedder(ctx, o.bertDir); err != nil {
			return 0, fmt.Errorf("--bert-dir: %w", err)
		}
		defer s.Embedder.Close()
	}
	if !o.noLLM {
		var b llm.Backend = &llm.API{Client: anthropic.NewClient(), Model: o.model}
		if o.backend == "claude-cli" {
			if b, err = llm.NewCLI(ctx, o.claudeBin, o.model); err != nil {
				return 0, fmt.Errorf("--claude-bin: %w", err)
			}
		}
		s.LLM = llm.NewClient(b, concurrency)
		cfg.Backend, cfg.BackendVersion, cfg.Model = o.backend, b.Version(), o.model
	}

	results, err := s.Run(ctx, cases, corpus, func(n int) {
		if len(cases) > 1 && s.LLM != nil {
			fmt.Fprintf(stderr, "scored %d/%d\n", n, len(cases))
		}
	})
	if err != nil {
		return 0, err
	}
	if s.LLM != nil {
		cfg.Usage = s.LLM.Usage()
	}
	write := report.Table
	if o.format == "json" {
		write = report.JSON
	}
	if err := write(stdout, cfg, results); err != nil {
		return 0, err
	}
	if o.noLLM {
		return exitOK, nil
	}
	return exitCode(results, o.minRecall, o.minPrecision), nil
}

func exitCode(rs []score.Result, minRecall, minPrecision float64) int {
	code := exitOK
	for _, r := range rs {
		switch {
		case r.Recall.Score == nil: // nothing was checked
			code = max(code, exitError)
		case facts.Count(r.Facts).Contradiction > 0,
			*r.Recall.Score == 0, // also a generated text without facts, which has no precision
			*r.Recall.Score < minRecall,
			r.Precision.Score != nil && *r.Precision.Score < minPrecision:
			code = max(code, exitFail)
		}
	}
	return code
}
