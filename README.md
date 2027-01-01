# vaporator

信頼できる文章（正解文）と LLM が生成した文章を比べ、生成文を採点する CLI です。日本語の障害報告を対象にしています。

- 両方の文章から 7 つの事実を LLM で抽出して比べ、PASS / REVIEW / FAIL を判定します。
- BLEU、ROUGE-L、METEOR、CIDEr-D、SPICE-LLM、BERTScore で文章の近さを測ります。これらは合否に使いません。事実を間違えた文にも高い点が付くためです（[記事](https://jedipunkz.rocks/post/llm-metrics-go/)）。

## 使い方

Go 1.27 以上が必要です。

```sh
go build ./cmd/vaporator
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

1 件を採点します。`--hyp -` で標準入力から読めます。

```sh
./vaporator score --ref ref.txt --hyp hyp.txt
```

複数件を採点します。

```sh
./vaporator score --input testdata/cases.jsonl
```

API key の代わりに Claude Code のログインを使います。

```sh
./vaporator score --input testdata/cases.jsonl --backend claude-cli --claude-bin /path/to/claude
```

文章を外部に送信せずに採点します。事実、判定、SPICE-LLM は出ません。

```sh
./vaporator score --input testdata/cases.jsonl --no-llm
```

`--no-llm` を付けない場合、両方の文章を Claude に送信します。

| フラグ | 既定 | 内容 |
|---|---|---|
| `--ref`, `--hyp` | なし | 正解文と生成文のファイル |
| `--input` | なし | JSONL ファイル。`--ref` / `--hyp` とは同時に使えない |
| `--format` | `table` | `table` か `json` |
| `--model` | `claude-opus-5-6` | 抽出と比較に使うモデル |
| `--backend` | `api` | `api` か `claude-cli` |
| `--claude-bin` | `claude` | `claude` コマンドのパス |
| `--bert-dir` | なし | BERTScore 用モデルの場所 |
| `--corpus` | 入力の正解文 | CIDEr-D の重みを決める正解文の JSONL（`ref` だけを読む） |
| `--no-llm` | false | LLM を使わない |

## 入力

JSONL は 1 行 1 件です。

```json
{"id":"db-pool","ref":"正解文","hyp":"生成文"}
```

`ref_facts` に 7 項目を書くと、正解文からの抽出を省いてその値を使います。書かれていない項目は `null` にします。

```json
{"target":"決済 API","cause":"DB コネクションプールの枯渇","scope":null,"value":12,"unit":"percent","action":"プールの上限を増やした","recovered":true}
```

| 項目 | 値 |
|---|---|
| `target`, `cause`, `action` | 文字列 |
| `scope` | `all`, `partial` |
| `value` | 数値 |
| `unit` | `percent`, `count`, `minute` |
| `recovered` | `true`, `false` |

## 判定と終了コード

| 判定 | 条件 | 終了コード |
|---|---|---|
| PASS | 一致した事実があり、違いがない | 0 |
| REVIEW | 矛盾はないが、片方の文章にしかない事実がある | 0 |
| FAIL | 矛盾する事実がある | 1 |
| UNKNOWN | 抽出や比較に失敗した。または、どちらの文章にも事実がない | 2 |
| SKIPPED | `--no-llm` を指定した | 0 |

複数件では最も大きい終了コードを返します。入力やフラグの誤りも 2 です。

数値、選択肢、真偽値はプログラムで比べます。文字列は、表記をそろえても違う場合だけ、元の文章同士がその項目について矛盾するかどうかを LLM が判定します。

## 指標

| 指標 | 範囲 | 注意 |
|---|---|---|
| FactF1 | 0〜1 | 7 項目の F1。両方とも `null` の項目は数えない |
| BLEU | 0〜1 | 1 文ごとに計算し、sacrebleu と同じ方法で平滑化する |
| ROUGE-L | 0〜1 | beta = 1 |
| METEOR | 0〜1 | 表記と辞書形で対応付ける。同義語は使わない |
| CIDEr-D | 0〜10 | 異なる正解文が 2 件以上必要。正解文の集合が変わると点も変わる |
| SPICE-LLM | 0〜1 | 物、属性、関係の組を LLM で抽出する。論文の SPICE とは比べられない |
| BERTScore | 0〜1 | 512 token 未満の文だけ。無関係な文でも 0.7 前後になる |

計算できない指標は 0 ではなく N/A とし、理由を表示します。

## BERTScore の準備

モデル（712 MB）をダウンロードし、最初の 9 層を切り出します。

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

## テスト

API key は不要です。`VAPORATOR_BERT_DIR` を指定すると BERTScore も確かめます。

```sh
go test ./...
VAPORATOR_BERT_DIR=$PWD/model go test ./internal/metrics
```

`testdata/cases.jsonl` は架空の障害 6 件です。障害ごとに、言い換えた文（paraphrase）、事実を 1 つ間違えた文（wrong）、事実を 1 つ抜いた文（missing）があります。
