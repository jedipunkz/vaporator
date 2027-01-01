# vaporator

A CLI that scores text written by an LLM against text you trust. It is made for incident reports in Japanese.

- It extracts the facts of both texts with an LLM, compares them, and counts those that match, contradict, are missing or were added. From these it computes precision, recall and F1.
- It measures how close the texts are with BLEU, ROUGE-L, METEOR, CIDEr-D, SPICE-LLM and BERTScore. These scores do not affect the exit code, because they are high even when a fact is wrong ([article in Japanese](https://jedipunkz.rocks/post/llm-metrics-go/)).

## Usage

Requires Go 1.27 or later.

```sh
go build ./cmd/vaporator
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Score one pair of texts. `--hyp -` reads from stdin.

```sh
./vaporator score --ref ref.txt --hyp hyp.txt
```

Score many pairs.

```sh
./vaporator score --input testdata/cases.jsonl
```

Use the login of Claude Code instead of an API key.

```sh
./vaporator score --input testdata/cases.jsonl --backend claude-cli --claude-bin /path/to/claude
```

Score without sending the texts anywhere. This gives no facts and no SPICE-LLM.

```sh
./vaporator score --input testdata/cases.jsonl --no-llm
```

Without `--no-llm`, both texts are sent to Claude.

| Flag | Default | Content |
|---|---|---|
| `--ref`, `--hyp` | none | Files with the trusted and the generated text |
| `--input` | none | JSON Lines file. Cannot be used with `--ref` or `--hyp` |
| `--format` | `table` | `table` or `json` |
| `--model` | `claude-opus-5-6` | Model that extracts and compares facts |
| `--backend` | `api` | `api` or `claude-cli` |
| `--claude-bin` | `claude` | Path of the `claude` command |
| `--bert-dir` | none | Directory of the model for BERTScore |
| `--corpus` | trusted texts of the input | JSON Lines file whose `ref` texts set the weights of CIDEr-D |
| `--min-recall` | 0 | Exit with 1 if a generated text has less than this share (0 to 1) of the facts of the trusted text |
| `--no-llm` | false | Do not use an LLM |

## Input

Each line of the JSON Lines file is one case.

```json
{"id":"db-pool","ref":"trusted text","hyp":"generated text"}
```

`ref_facts` gives the facts of the trusted text, so that they are not extracted. All seven fields are required. Write `null`, or an empty list, for what the text does not say.

```json
{"target":"payment API","cause":"DB connection pool exhausted","scope":null,"values":[{"of":"error rate","value":12,"unit":"percent"}],"action":"raised the pool limit","recovered":true,"others":["detected by an alert at 14:09"]}
```

| Field | Value |
|---|---|
| `target`, `cause`, `action` | String |
| `scope` | `all`, `partial` |
| `values` | List of numbers that give the size of the impact. `of` says what the number counts, `unit` is `percent`, `count` or `minute` |
| `recovered` | `true`, `false` |
| `others` | List of strings, one per fact that the other fields cannot hold, such as times, detection, data loss, follow-ups and owners |

## Facts

```
Facts
  match  contradiction  missing  added  precision  recall     F1
      5              1        1      0      0.833   0.714  0.769

Differences
  contradiction: others
    ref  "detected at 14:09"
    hyp  "detected at 14:29"
  missing: action
    ref  "raised the pool limit"
```

| Result | Meaning |
|---|---|
| match | Both texts say it |
| contradiction | The texts cannot both be true |
| missing | Only the trusted text says it |
| added | Only the generated text says it |

- Precision is the share of the facts of the generated text that match. Recall is the same for the trusted text.
- Look at the contradictions first. One contradiction among many matches still gives a high F1.
- There is no pass or fail. The numbers cover only the facts that were extracted, so they do not prove that the whole text is right.

`scope`, `recovered` and facts that are written the same way in both texts are compared in code. The LLM checks each of the others against the whole other text.

## Exit codes

| Exit code | Condition |
|---|---|
| 0 | None of the below, or `--no-llm` was given |
| 1 | A fact contradicts the trusted text, or recall is under `--min-recall` |
| 2 | Extraction or comparison failed, the trusted text has no facts, or the input or flags are invalid |

With several cases, the highest exit code wins. Missing facts alone give 0 unless `--min-recall` is set.

## Metrics

| Metric | Range | Notes |
|---|---|---|
| FactF1 | 0 to 1 | F1 of the precision and recall of the facts |
| BLEU | 0 to 1 | Sentence level, smoothed like sacrebleu |
| ROUGE-L | 0 to 1 | beta = 1 |
| METEOR | 0 to 1 | Matches surface and dictionary forms, no synonyms |
| CIDEr-D | 0 to 10 | Needs two or more different trusted texts. Scores change with the set of trusted texts. Only for short texts: a difference of 20 words in length already brings the score close to 0 |
| SPICE-LLM | 0 to 1 | An LLM extracts objects, attributes and relations. Not comparable with SPICE of the paper |
| BERTScore | 0 to 1 | Only for texts under 512 tokens. Unrelated texts still get about 0.7 |

A metric that cannot be computed is N/A with a reason, not 0.

## Setup for BERTScore

Download the model (712 MB) and keep its first 9 layers.

```sh
pip install onnx
mkdir -p model
BASE=https://huggingface.co/Xenova/bert-base-multilingual-cased/resolve/main
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json; do
  curl -fL -o model/$f $BASE/$f
done
curl -fL -o full.onnx $BASE/onnx/model.onnx
python scripts/cut_model.py full.onnx model/model.onnx
./vaporator score --input testdata/cases.jsonl --bert-dir model
```

## Tests

The tests need no API key. Set `VAPORATOR_BERT_DIR` to check BERTScore too.

```sh
go test ./...
VAPORATOR_BERT_DIR=$PWD/model go test ./internal/metrics
```

`testdata/cases.jsonl` has six fictional incidents in Japanese, the language that the tool scores. Each has a paraphrase, a text with one wrong fact (`wrong`) and a text with one fact left out (`missing`).

`testdata/long.jsonl` has one longer report with a timeline and follow-ups, with the same kinds of changes.

To measure how often the facts are compared right, run both files with a real LLM. This uses the login of Claude Code and sends about 60 requests per run.

```sh
VAPORATOR_EVAL_CLAUDE=$(command -v claude) VAPORATOR_EVAL_RUNS=3 go test -count=1 -run TestAccuracy -v ./internal/facts
```
