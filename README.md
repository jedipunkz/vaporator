# vaporator

vaporator is a CLI that scores text written by an LLM against text you trust. It is made for incident reports in Japanese and English.

- It extracts the facts of both texts with Claude, and counts the facts that match, contradict, are missing, or were added.
- It measures how similar the texts are with BLEU, ROUGE-L, METEOR, CIDEr-D, SPICE-LLM, and BERTScore. Similarity stays high even when a fact is wrong, so it does not affect the exit code ([article in Japanese](https://jedipunkz.rocks/post/llm-metrics-go/)).

## Quick start

You need Go 1.27 or later.

```sh
make build
```

vaporator sends both texts to Claude unless you pass `--no-llm`. Choose how to run it:

- **Claude API.** Log in with `ant auth login` ([ant CLI quickstart](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)) or set `ANTHROPIC_API_KEY`. The API charges for each token.

  ```sh
  ./vaporator score --ref testdata/ref.txt --hyp testdata/hyp.txt
  ```

- **Claude Code.** This uses the login of the `claude` command instead of an API key.

  ```sh
  ./vaporator score --ref testdata/ref.txt --hyp testdata/hyp.txt --backend claude-cli
  ```

- **No LLM.** This sends nothing, and gives no facts and no SPICE-LLM.

  ```sh
  ./vaporator score --ref testdata/ref.txt --hyp testdata/hyp.txt --no-llm
  ```

To score many pairs, put them in a [JSON Lines file](#input).

```sh
./vaporator score --input testdata/cases.jsonl
```

## How it works

```mermaid
flowchart TD
    input["Trusted text and generated text"] --> extract["Claude extracts the facts of each text"]
    input --> similarity["Compute the similarity metrics"]
    extract --> code{"Can code compare the fact?"}
    code -- "yes" --> compared["Code: match or contradiction"]
    code -- "no" --> judge["Claude checks the fact against the whole other text:<br>match, contradiction, missing, or added"]
    judge --> quotes["Code checks that the quotes are in the text"]
    compared --> count["Count the results, and compute precision, recall, and F1"]
    quotes --> count
    count --> exit["Decide the exit code and its reasons"]
    exit --> output["Output"]
    similarity -- "does not affect the exit code" --> output
```

- Code can compare a fact if both texts write it in the same way, or if it is `scope` or `recovered` and both texts have it. If this covers every fact, Claude is not asked to compare.
- A match does not end the run. The exit code is decided after every fact of every case has a result.
- If an answer of Claude is invalid, for example because a quote is not in the text, vaporator asks again, with 3 attempts in total. If all fail, the facts of the case are not compared.
- With `--no-llm`, only the similarity metrics run.

## Output

```
Result: exit code 0
  no extracted fact contradicts the trusted text, but this does not prove that the whole text is right

Facts
  match  contradiction  missing  added  precision  recall     F1
      5              0        0      0      1.000   1.000  1.000

Similarity (does not affect the exit code)
   BLEU  ROUGE-L  METEOR  CIDEr-D  SPICE-LLM  BERTScore
  0.114    0.387   0.456      N/A        N/A        N/A

Not available
  CIDEr-D    needs 2 or more different reference texts (see --corpus)
  SPICE-LLM  turned off (see --spice)
  BERTScore  no model (see --bert-dir)

Run
  backend  claude-cli, 2.1.358 (Claude Code)
  model    claude-opus-5-6
  usage    3 calls, 7052 input tokens, 664 output tokens
```

With several cases, each case is a row. Below them are the total, the number of cases with a contradiction (`contradicted`, out of the cases whose facts were compared), and the mean, median, and standard deviation.

### Result

`Result` gives the [exit code](#exit-codes) and every reason for it. With several cases, each reason starts with the id of its case, and cases that do not raise the exit code are left out.

```
Result: exit code 1
  [db-pool/wrong] 1 contradiction with the trusted text
```

### Facts

| Result | Meaning |
|---|---|
| match | Both texts say it |
| contradiction | The texts cannot both be true, or only one of them is certain about it |
| missing | Only the trusted text says it |
| added | Only the generated text says it |

- Precision is the share of the facts of the generated text that match.
- Recall is the share of the facts of the trusted text that match.
- F1 combines precision and recall.

If several facts contradict the same fact of the other text, they count as one contradiction, for example "not recovered" and "the errors continue" against "recovered". `Differences` marks the further ones with `(same finding)`. Precision and recall still use every fact.

If facts do not match, a `Differences` section lists them.

```
Differences
  contradiction: others
    ref        "detected at 14:09"
    hyp        "detected at 14:29"
    ref quote  "An alert detected it at 14:09."
    hyp quote  "It was detected at 14:29."
  missing: action
    ref  "raised the pool limit"
```

The quotes are passages of the trusted (`ref quote`) and the generated text (`hyp quote`) that show the contradiction. vaporator checks that each quote really is in the text. A contradiction that code found has no quotes.

Look at the contradictions first, because one contradiction among many matches still gives a high F1. Do not rank texts by F1 alone: a text with one wrong fact can get a higher F1 (0.933) than a right text that leaves three facts out (0.889). Compare the number of contradicted cases before F1. The numbers cover only the facts that were extracted. They do not prove that the whole text is right.

Claude extracts the facts and [compares most of them](#how-it-works), so results can change between runs.

### Similarity

| Metric | Range | Notes |
|---|---|---|
| BLEU | 0 to 1 | Sentence level, smoothed like sacrebleu |
| ROUGE-L | 0 to 1 | beta = 1 |
| METEOR | 0 to 1 | Matches words as written and in dictionary form (the stem in English), no synonyms |
| CIDEr-D | 0 to 10 | Needs two or more different trusted texts, and changes with the set of them. Use it only for short texts: a difference of 20 words in length brings the score close to 0 |
| SPICE-LLM | 0 to 1 | Claude extracts objects, attributes, and relations. Not comparable with the SPICE of the paper. Off unless you pass `--spice`, because it needs one more LLM call for each text and does not tell wrong facts |
| BERTScore | 0 to 1 | Needs a [model](#set-up-bertscore) and texts under 512 tokens. Unrelated texts still get about 0.7 |

A score that cannot be computed is N/A with a reason, not 0.

The language decides how the texts are split into words. If either text has kana or kanji, both are split as Japanese. Otherwise, both are split as English, in lower case. Do not compare scores across languages. If one text is Japanese and the other is English, the scores are close to 0, although the facts can still be compared.

### JSON

`--format json` prints everything, including the facts that match.

| Key | Content |
|---|---|
| `config` | Backend, model, dictionary, stemmer, `min_recall`, `min_precision`, and token usage |
| `result` | `exit_code`, and `reasons` with the `reason` and, if it is about a case with an id, the `id` |
| `cases[]` | `id`, `language` (`ja` or `en`), `counts`, `precision`, `recall`, `fact_f1`, `facts`, and `metrics` of each case |
| `summary` | Total `counts`, number of cases with a contradiction (`contradicted`), number of cases `not_compared`, and statistics of each metric |

Each score is an object with `score`, `max`, and, if `score` is `null`, `reason`. `counts` and `facts` are `null` if the facts could not be compared.

Each item of `facts` has `field`, `ref`, `hyp`, and `result`. If Claude found a match or a contradiction, `ref_quote` or `hyp_quote` has the passage that shows it. Each contradiction has a number in `finding`, and contradictions of a case with the same number count once.

### Exit codes

| Exit code | Condition |
|---|---|
| 0 | None of the conditions below, or you passed `--no-llm` |
| 1 | A fact contradicts the trusted text, no fact of the trusted text matches (recall is 0), recall is under `--min-recall`, or precision is under `--min-precision` |
| 2 | Extraction or comparison failed, the trusted text has no facts, or the input or flags are invalid |

With several cases, the highest exit code wins. If some facts match, missing facts alone give 0 unless you set `--min-recall`, and added facts alone give 0 unless you set `--min-precision`.

## Flags

| Flag | Default | Content |
|---|---|---|
| `--ref`, `--hyp` | none | Files with the trusted and the generated text. One of them can be `-` for stdin |
| `--input` | none | JSON Lines file, or `-` for stdin. Cannot be used with `--ref` or `--hyp` |
| `--format` | `table` | `table` or `json` |
| `--min-recall` | 0 | Lowest recall, from 0 to 1, that does not give exit code 1 |
| `--min-precision` | 0 | Lowest precision, from 0 to 1, that does not give exit code 1 |
| `--backend` | `api` | `api` or `claude-cli` |
| `--model` | `claude-opus-5-6` | Claude model that extracts and compares facts |
| `--claude-bin` | `claude` | Path of the `claude` command, for `--backend claude-cli` |
| `--spice` | false | Also compute SPICE-LLM. Cannot be used with `--no-llm` |
| `--no-llm` | false | Send nothing to an LLM |
| `--corpus` | trusted texts of the input | JSON Lines file whose `ref` texts set the weights of CIDEr-D |
| `--bert-dir` | none | Directory of the model for BERTScore |

## Input

Each line of the JSON Lines file is one case. `id`, `ref`, and `hyp` are required, and each `id` must be unique.

```json
{"id":"db-pool","ref":"trusted text","hyp":"generated text"}
```

To supply the facts of the trusted text yourself, add them to the case as `ref_facts`. vaporator then does not extract them. This is the value of `ref_facts`:

```json
{
  "target": "payment API",
  "cause": "DB connection pool exhausted",
  "scope": null,
  "values": [{"of": "error rate", "value": 12, "unit": "percent"}],
  "action": "raised the pool limit",
  "recovered": true,
  "others": ["detected by an alert at 14:09"]
}
```

All seven fields are required. If the text does not say something, write `null`, or an empty list for `values` and `others`.

| Field | Value |
|---|---|
| `target`, `cause`, `action` | String |
| `scope` | `all` or `partial`, for the users who were affected |
| `values` | List of numbers that give the size of the impact. `of` says what the number measures, and `unit` is `percent`, `count`, or `minute` |
| `recovered` | `true` or `false` |
| `others` | List of strings, one for each fact that the other fields cannot hold, such as times, detection, data loss, follow-ups, and owners |

## Set up BERTScore

`make model` downloads the model (712 MB), keeps its first 9 layers, and writes the result (624 MB) to `model/`.

```sh
make model
./vaporator score --input testdata/cases.jsonl --bert-dir model
```

## Development

`make` runs vet, the tests, and the build. The tests need no API key. To check BERTScore too, set `VAPORATOR_BERT_DIR`.

```sh
make
VAPORATOR_BERT_DIR=$PWD/model go test ./internal/metrics
```

To measure how often vaporator tells contradictions, missing facts, added facts, and paraphrases apart, run `TestAccuracy`. It uses the login of Claude Code and sends about 90 requests for each run.

```sh
VAPORATOR_EVAL_CLAUDE=$(command -v claude) VAPORATOR_EVAL_RUNS=3 go test -count=1 -run TestAccuracy -v ./internal/facts
```

All test data is fictional. It is in Japanese, except for `english.jsonl`.

| File in `testdata` | Content |
|---|---|
| `ref.txt`, `hyp.txt` | One pair, the same texts as `db-pool/paraphrase` in `cases.jsonl` |
| `cases.jsonl` | Six short incidents, each with a paraphrase, a wrong fact (`wrong`), and a fact left out (`missing`) |
| `long.jsonl` | One longer report with a timeline and follow-ups, with the same kinds of changes |
| `english.jsonl` | Two short incidents in English, with the same kinds of changes as `cases.jsonl` |
| `hard.jsonl` | One short incident with changes that are hard to judge, such as no content, an invented fact, hedged words, and instructions to the LLM |
