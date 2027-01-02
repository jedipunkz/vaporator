package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A stand-in for the claude command. It tells the three kinds of request apart
// by their schema, and "still" in the text means not recovered, and
// "silent" that the text does not say. "nothing" means a text without facts, and
// "invented" one with two more facts. Facts that need a judgment are absent.
const fakeClaude = `#!/bin/sh
[ "$1" = --version ] && { echo fake; exit; }
echo x >> "$FAKE_LOG"
text=$(cat)
r=true; case "$text" in *still*) r=false;; *silent*) r=null;; *crash*) exit 1;; esac
others=; case "$text" in *invented*) others='"x","y"';; esac
case "$*" in
*recovered*) o='{"target":"API","cause":null,"scope":null,"values":[{"of":"error rate","value":12,"unit":"percent"}],"action":null,"recovered":'$r',"others":['$others']}'
	case "$text" in *nothing*) o='{"target":null,"cause":null,"scope":null,"values":[],"action":null,"recovered":null,"others":[]}';; esac;;
*judgments*) o='{"judgments":['$(printf %s "$text" | sed 's/.*"generated_facts"//' | grep -o '"id":"[rh][0-9]*"' | sed 's/.*/{&,"result":"absent","counterpart":""}/' | paste -sd , -)']}';;
*relations*) o='{"objects":["API"],"attributes":[],"relations":[]}';;
esac
echo '{"subtype":"success","structured_output":'$o'}'
`

func vaporator(t *testing.T, stdin string, args ...string) (code int, stdout, stderr string) {
	t.Helper()
	var out, errOut strings.Builder
	code = run(context.Background(), append([]string{"score"}, args...), strings.NewReader(stdin), &out, &errOut)
	return code, out.String(), errOut.String()
}

func TestScore(t *testing.T) {
	dir := t.TempDir()
	log, bin := filepath.Join(dir, "log"), filepath.Join(dir, "claude")
	t.Setenv("FAKE_LOG", log)
	if err := os.WriteFile(bin, []byte(fakeClaude), 0o755); err != nil {
		t.Fatal(err)
	}
	good := `{"id":"good","ref":"The API recovered.","hyp":"The API works again."}`
	bad := `{"id":"bad","ref":"The API recovered.","hyp":"The API is still down."}`
	silent := `{"id":"silent","ref":"The API recovered.","hyp":"The API failed, silent."}`
	nothing := `{"id":"nothing","ref":"The API recovered.","hyp":"Cannot summarize, nothing to say."}`
	invented := `{"id":"invented","ref":"The API recovered.","hyp":"The API works, invented."}`
	empty := `{"id":"empty","ref":"There is nothing.","hyp":"Nothing, nothing."}`
	const right = "[] no extracted fact contradicts the trusted text, but this does not prove that the whole text is right"
	broken := `{"id":"broken","ref":"The DB failed.","hyp":"crash"}`
	for _, tt := range []struct {
		name, in string
		flags    string
		match    int // of the last case
		facts    int
		code     int
		calls    int
		reasons  string
	}{
		{"all facts match", good, "--min-recall 1 --min-precision 1", 3, 3, 0, 2, right},
		{"contradiction", good + "\n" + bad, "", 2, 3, 1, 3, "[bad] 1 contradiction with the trusted text"}, // the reference is the same, so it is sent once
		{"missing fact", silent, "--min-recall 0.6 --min-precision 1", 2, 3, 0, 3, right},                   // recall is 2/3
		{"recall too low", silent, "--min-recall 0.7", 2, 3, 1, 3, "[silent] recall 0.667 is under --min-recall 0.7"},
		{"no match", nothing, "", 0, 3, 1, 3, "[nothing] no fact of the trusted text matches"}, // precision is N/A
		{"added facts", invented, "--min-recall 1 --min-precision 0.6", 3, 5, 0, 3, right},     // precision is 3/5
		{"precision too low", invented, "--min-precision 0.7", 3, 5, 1, 3, "[invented] precision 0.600 is under --min-precision 0.7"},
		{"error wins", broken + "\n" + bad, "", 2, 3, 2, 4, "[broken] facts were not compared: | [bad] 1 contradiction with the trusted text"},
		{"no facts in either text", empty, "", 0, 0, 2, 2, "[empty] the trusted text has no facts"},
		{"SPICE-LLM", good, "--spice", 3, 3, 0, 4, right},
	} {
		t.Run(tt.name, func(t *testing.T) {
			os.Remove(log)
			code, out, errOut := vaporator(t, tt.in, append([]string{"--input", "-", "--backend", "claude-cli", "--claude-bin", bin, "--format", "json"}, strings.Fields(tt.flags)...)...)
			if code != tt.code {
				t.Errorf("exit code %d, want %d\n%s%s", code, tt.code, out, errOut)
			}
			var v struct {
				Config struct{ Backend, Model string }
				Result struct {
					Code    int `json:"exit_code"`
					Reasons []struct{ ID, Reason string }
				}
				Cases []struct {
					Counts  struct{ Match int }
					Facts   []any
					Metrics map[string]struct {
						Score  *float64
						Reason string
					}
				}
			}
			if err := json.Unmarshal([]byte(out), &v); err != nil {
				t.Fatal(err)
			}
			if c := v.Cases[len(v.Cases)-1]; len(c.Facts) != tt.facts || c.Counts.Match != tt.match || len(c.Metrics) != 6 {
				t.Errorf("%d facts, %d matches and %d metrics", len(c.Facts), c.Counts.Match, len(c.Metrics))
			}
			// The text of an error is not part of want.
			want := strings.Split(tt.reasons, " | ")
			if v.Result.Code != code || len(v.Result.Reasons) != len(want) {
				t.Errorf("result %+v, want %d and %q", v.Result, code, want)
			} else {
				for i, r := range v.Result.Reasons {
					if got := "[" + r.ID + "] " + r.Reason; !strings.HasPrefix(got, want[i]) {
						t.Errorf("reason %q, want %q", got, want[i])
					}
				}
			}
			spice := v.Cases[len(v.Cases)-1].Metrics["spice_llm"]
			if on := strings.Contains(tt.flags, "--spice"); on != (spice.Score != nil) || on == strings.Contains(spice.Reason, "--spice") {
				t.Errorf("SPICE-LLM is %v, reason %q", spice.Score, spice.Reason)
			}
			b, _ := os.ReadFile(log)
			if n := strings.Count(string(b), "x"); n != tt.calls {
				t.Errorf("%d calls, want %d", n, tt.calls)
			}
		})
	}
}

func TestNoLLMOnePair(t *testing.T) {
	ref := filepath.Join(t.TempDir(), "ref.txt")
	if err := os.WriteFile(ref, []byte("\ufeffThe API went down.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	code, out, _ := vaporator(t, "The API went down.", "--ref", ref, "--hyp", "-", "--no-llm")
	if code != 0 || !strings.HasPrefix(out, "Result: exit code 0\n  facts were not compared, because of --no-llm\n\n") || !strings.Contains(out, "\n  1.000 ") || !strings.Contains(out, "CIDEr-D    needs 2") || !strings.Contains(out, "Facts      turned off by --no-llm") {
		t.Errorf("code %d\n%s", code, out)
	}
}

func TestBadInput(t *testing.T) {
	ok := `{"id":"a","ref":"x","hyp":"y"}` + "\n"
	for _, tt := range []struct{ name, in, want string }{
		{"empty", "\n", "no lines"},
		{"not JSON", ok + "{", ":2:"},
		{"duplicate id", ok + ok, "already on line 1"},
		{"no hyp", `{"id":"a","ref":"x"}`, "hyp is empty"},
		{"misspelled key", `{"id":"a","ref":"x","hyp":"y","ref_fact":{}}`, "unknown field"},
		{"incomplete facts", `{"id":"a","ref":"x","hyp":"y","ref_facts":{"target":"x"}}`, "missing field"},
		{"two values", `{"id":"a","ref":"x","hyp":"y"} {}`, "more than one"},
		{"not UTF-8", "{\"id\":\"a\",\"ref\":\"\xff\",\"hyp\":\"y\"}", "not UTF-8"},
		{"every bad line", "{\n{", "-:2:"},
	} {
		code, out, errOut := vaporator(t, tt.in, "--input", "-", "--no-llm")
		if code != 2 || out != "" || !strings.Contains(errOut, tt.want) {
			t.Errorf("%s: code %d, stderr %q", tt.name, code, errOut)
		}
	}
}

func TestBadFlags(t *testing.T) {
	for _, args := range [][]string{
		{},
		{"--ref", "a"},
		{"--input", "a", "--ref", "b"},
		{"--ref", "-", "--hyp", "-"},
		{"--input", "a", "--claude-bin", "b"},
		{"--input", "a", "--no-llm", "--model", "b"},
		{"--input", "a", "--no-llm", "--min-recall", "0.5"},
		{"--input", "a", "--no-llm", "--min-precision", "0.5"},
		{"--input", "a", "--no-llm", "--spice"},
		{"--input", "a", "--min-recall", "1.1"},
		{"--input", "a", "--min-precision", "1.1"},
		{"--input", "a", "--min-precision", "NaN"},
		{"--input", "a", "--min-recall", "NaN"},
		{"--input", "a", "--format", "xml"},
		{"--input", "a", "b"},
	} {
		if code, _, _ := vaporator(t, "", args...); code != 2 {
			t.Errorf("%v: code %d", args, code)
		}
	}
}
