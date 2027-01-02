package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthropics/anthropic-sdk-go/v2"
	"github.com/anthropics/anthropic-sdk-go/v2/option"
)

var testReq = Request{System: "s", Input: "i", Schema: map[string]any{
	"type": "object", "required": []string{"a"},
	"properties": map[string]any{"a": map[string]any{"type": "integer"}}, "additionalProperties": false,
}}

// serve answers with the given stop reasons and texts in order.
func serve(t *testing.T, answers ...[2]string) (*Client, *[]int) {
	var maxTokens []int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			MaxTokens int `json:"max_tokens"`
		}
		b, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(b, &body); err != nil {
			t.Error(err)
		}
		if len(maxTokens) >= len(answers) {
			t.Error("too many requests")
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		a := answers[len(maxTokens)]
		maxTokens = append(maxTokens, body.MaxTokens)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"id":"m","type":"message","role":"assistant","model":"x","content":[{"type":"text","text":%q}],"stop_reason":%q,"usage":{"input_tokens":10,"output_tokens":5}}`, a[1], a[0])
	}))
	t.Cleanup(srv.Close)
	return NewClient(&API{Model: "x", Client: anthropic.NewClient(
		option.WithBaseURL(srv.URL), option.WithAPIKey("test"), option.WithMaxRetries(0))}, 1), &maxTokens
}

func TestAPIRetries(t *testing.T) {
	c, sent := serve(t, [2]string{"max_tokens", `{"a":`}, [2]string{"schema_enforcement_failed", ""}, [2]string{"end_turn", `{"a":1}`})
	var out struct{ A int }
	if err := c.Ask(context.Background(), testReq, &out); err != nil || out.A != 1 {
		t.Fatalf("got %v %v", out, err)
	}
	if s := *sent; s[1] != 2*s[0] || s[2] != s[1] {
		t.Errorf("max_tokens = %v", s)
	}
	if u := c.Usage(); u != (Usage{3, 30, 15}) {
		t.Errorf("usage = %v", u)
	}
}

func TestAPIFailures(t *testing.T) {
	var out any
	c, _ := serve(t, [2]string{"refusal", ""})
	if _, ok := errors.AsType[*RefusalError](c.Ask(context.Background(), testReq, &out)); !ok {
		t.Error("refusal: wrong error, or it was retried")
	}
	missing := [2]string{"end_turn", `{}`}
	c, _ = serve(t, missing, missing, missing)
	if _, ok := errors.AsType[*SchemaError](c.Ask(context.Background(), testReq, &out)); !ok {
		t.Error("missing field: wrong error")
	}
}

func TestCheck(t *testing.T) {
	answer := func(json string) [2]string { return [2]string{"end_turn", json} }
	var out struct{ A, B int }
	req := testReq
	req.Check = func() error {
		if out.A != 1 || out.B != 0 {
			return fmt.Errorf("got %v", out)
		}
		return nil
	}

	// B of the first answer must not stay in the second one.
	c, _ := serve(t, answer(`{"a":2,"b":2}`), answer(`{"a":1}`))
	if err := c.Ask(context.Background(), req, &out); err != nil {
		t.Error(err)
	}
	if u := c.Usage(); u != (Usage{2, 20, 10}) {
		t.Errorf("usage = %v", u)
	}

	// Failures of the API and of the check share the attempts: serve fails the
	// test at a fourth request.
	c, sent := serve(t, [2]string{"max_tokens", ""}, answer(`{"a":2}`), answer(`{"a":3}`))
	if _, ok := errors.AsType[*SchemaError](c.Ask(context.Background(), req, &out)); !ok || len(*sent) != 3 {
		t.Errorf("wrong error, or %d requests", len(*sent))
	}

	c, sent = serve(t, answer(`{"a":2}`), [2]string{"refusal", ""})
	if _, ok := errors.AsType[*RefusalError](c.Ask(context.Background(), req, &out)); !ok || len(*sent) != 2 {
		t.Errorf("wrong error, or %d requests", len(*sent))
	}
}

func TestCLI(t *testing.T) {
	dir := t.TempDir()
	script := `#!/bin/sh
[ "$1" = --version ] && { echo 1.2.3; exit; }
text=$(cat)
case "$text" in
i) echo '{"subtype":"success","structured_output":{"a":7},"usage":{"input_tokens":1,"cache_read_input_tokens":2,"output_tokens":3}}';;
schema) echo '{"subtype":"error_max_structured_output_retries","is_error":true,"usage":{"input_tokens":1}}'; exit 1;;
*) echo '{"subtype":"success","is_error":true,"result":"Please run /login"}'; exit 1;;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "fake"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	b, err := NewCLI(context.Background(), "./fake", "x") // relative, although it runs elsewhere
	if err != nil {
		t.Fatal(err)
	}
	c := NewClient(b, 1)
	var out struct{ A int }
	if err := c.Ask(context.Background(), testReq, &out); err != nil || out.A != 7 {
		t.Fatalf("got %v %v", out, err)
	}
	if u := c.Usage(); b.Version() != "1.2.3" || u != (Usage{1, 3, 3}) {
		t.Errorf("version %q, usage %v", b.Version(), u)
	}
	bad := testReq
	bad.Input = "other"
	if err := c.Ask(context.Background(), bad, &out); err == nil {
		t.Error("a failed command gave no error")
	} else {
		t.Log(err)
	}
	c = NewClient(b, 1)
	bad.Input = "schema" // the command has retried it already
	if err := c.Ask(context.Background(), bad, &out); err == nil || c.Usage().Calls != 1 {
		t.Errorf("got %v after %d calls", err, c.Usage().Calls)
	}
	c = NewClient(b, 1)
	invalid := testReq
	invalid.Check = func() error { return errors.New("invalid") }
	if err := c.Ask(context.Background(), invalid, &out); err == nil || c.Usage() != (Usage{3, 9, 9}) {
		t.Errorf("got %v, usage %v", err, c.Usage())
	}
	if _, err := NewCLI(context.Background(), "./none", "x"); err == nil {
		t.Error("a missing command gave no error")
	}
}
