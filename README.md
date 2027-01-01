# vaporator

A CLI that scores text written by an LLM against text you trust. It is made for incident reports in Japanese.

- It extracts seven facts from both texts with an LLM, compares them, and answers PASS, REVIEW or FAIL.
- It measures how close the texts are with BLEU, ROUGE-L, METEOR, CIDEr-D, SPICE-LLM and BERTScore. These scores do not affect the verdict, because they are high even when a fact is wrong ([article in Japanese](https://jedipunkz.rocks/post/llm-metrics-go/)).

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

Score without sending the texts anywhere. This gives no facts, no verdict and no SPICE-LLM.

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
| `--no-llm` | false | Do not use an LLM |

## Input

Each line of the JSON Lines file is one case.

```json
{"id":"db-pool","ref":"trusted text","hyp":"generated text"}
```

`ref_facts` gives the seven facts of the trusted text, so that they are not extracted. Write `null` for what the text does not say.

```json
{"target":"payment API","cause":"DB connection pool exhausted","scope":null,"value":12,"unit":"percent","action":"raised the pool limit","recovered":true}
```

| Field | Value |
|---|---|
| `target`, `cause`, `action` | String |
| `scope` | `all`, `partial` |
| `value` | Number |
| `unit` | `percent`, `count`, `minute` |
| `recovered` | `true`, `false` |

## Verdicts and exit codes

| Verdict | Condition | Exit code |
|---|---|---|
| PASS | Some facts match and none differ | 0 |
| REVIEW | No contradiction, but only one of the texts has a certain fact | 0 |
| FAIL | A fact contradicts the trusted text | 1 |
| UNKNOWN | Extraction or comparison failed, or neither text has a fact | 2 |
| SKIPPED | `--no-llm` was given | 0 |

With several cases, the highest exit code wins. Invalid input and flags also give 2.

Numbers, choices and booleans are compared in code. Strings that still differ after normalization go to the LLM, which decides whether the original texts contradict each other on that field.

## Metrics

| Metric | Range | Notes |
|---|---|---|
| FactF1 | 0 to 1 | F1 over the seven facts. Fields that are `null` on both sides do not count |
| BLEU | 0 to 1 | Sentence level, smoothed like sacrebleu |
| ROUGE-L | 0 to 1 | beta = 1 |
| METEOR | 0 to 1 | Matches surface and dictionary forms, no synonyms |
| CIDEr-D | 0 to 10 | Needs two or more different trusted texts. Scores change with the set of trusted texts |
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
