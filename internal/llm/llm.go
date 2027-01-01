// Package llm asks Claude for JSON that matches a schema.
package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
)

// Request is one question. Input is untrusted text, so it is kept apart from
// the instructions in System.
type Request struct {
	System string
	Input  string
	// Schema is a JSON Schema of an object. Every name in its "required" list
	// has to be in the answer.
	Schema map[string]any
}

// Backend answers a request with JSON.
type Backend interface {
	// Generate returns JSON that has every required field. Usage is valid even
	// when err is not nil.
	Generate(ctx context.Context, req Request) (json.RawMessage, Usage, error)
	// Version identifies the backend in the output.
	Version() string
}

// Usage adds up every response, including the discarded ones. Responses that
// the SDK or the claude command retried by itself are not visible here.
type Usage struct {
	Calls  int64 `json:"calls"`
	Input  int64 `json:"input_tokens"`
	Output int64 `json:"output_tokens"`
}

func (u *Usage) add(v Usage) {
	u.Calls += v.Calls
	u.Input += v.Input
	u.Output += v.Output
}

// The API returns these three failures with HTTP 200, so the SDK reports no error.

// RefusalError means that the model declined the request.
type RefusalError struct{ Category string }

func (e *RefusalError) Error() string { return fmt.Sprintf("refused (category %q)", e.Category) }

// TruncatedError means that the output hit max_tokens.
type TruncatedError struct{ MaxTokens int64 }

func (e *TruncatedError) Error() string {
	return fmt.Sprintf("truncated at max_tokens=%d", e.MaxTokens)
}

// SchemaError means that the output does not match the schema.
type SchemaError struct{ Reason string }

func (e *SchemaError) Error() string { return "schema mismatch: " + e.Reason }

// Client limits how many requests run at once and adds up their usage.
type Client struct {
	backend Backend
	slots   chan struct{}
	mu      sync.Mutex
	usage   Usage
}

func NewClient(b Backend, concurrency int) *Client {
	return &Client{backend: b, slots: make(chan struct{}, concurrency)}
}

func (c *Client) Version() string { return c.backend.Version() }

func (c *Client) Usage() Usage {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.usage
}

// Ask decodes the answer to req into out.
func (c *Client) Ask(ctx context.Context, req Request, out any) error {
	select {
	case c.slots <- struct{}{}:
		defer func() { <-c.slots }()
	case <-ctx.Done():
		return ctx.Err()
	}
	raw, usage, err := c.backend.Generate(ctx, req)
	c.mu.Lock()
	c.usage.add(usage)
	c.mu.Unlock()
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return &SchemaError{Reason: err.Error()}
	}
	return nil
}

// checkRequired reports missing fields, because json.Unmarshal alone cannot
// tell a missing field from null.
func checkRequired(raw []byte, schema map[string]any) error {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return &SchemaError{Reason: err.Error()}
	}
	required, _ := schema["required"].([]string)
	for _, name := range required {
		if _, ok := fields[name]; !ok {
			return &SchemaError{Reason: "missing field " + name}
		}
	}
	return nil
}
