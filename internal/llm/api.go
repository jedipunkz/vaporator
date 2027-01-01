package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/anthropics/anthropic-sdk-go/v2"
)

const (
	maxAttempts    = 3
	startMaxTokens = 4096 // includes thinking tokens
)

// API calls the Claude API.
type API struct {
	Client anthropic.Client
	Model  string
}

func (a *API) Version() string { return "anthropic-sdk-go" }

// Generate retries in a way that depends on the kind of failure.
func (a *API) Generate(ctx context.Context, req Request) (json.RawMessage, Usage, error) {
	var usage Usage
	var err error
	maxTokens := int64(startMaxTokens)
	for range maxAttempts {
		var raw json.RawMessage
		if raw, err = a.once(ctx, req, maxTokens, &usage); err == nil {
			return raw, usage, nil
		}
		if _, ok := errors.AsType[*TruncatedError](err); ok {
			maxTokens *= 2
			continue
		}
		if _, ok := errors.AsType[*SchemaError](err); ok {
			continue // the same request can succeed
		}
		return nil, usage, err // refusals, and API errors that the SDK already retried
	}
	return nil, usage, fmt.Errorf("gave up after %d attempts: %w", maxAttempts, err)
}

func (a *API) once(ctx context.Context, req Request, maxTokens int64, usage *Usage) (json.RawMessage, error) {
	res, err := a.Client.Messages.New(ctx, anthropic.MessageNewParams{
		Model:     anthropic.Model(a.Model),
		MaxTokens: maxTokens,
		System:    []anthropic.TextBlockParam{{Text: req.System}},
		Messages:  []anthropic.MessageParam{anthropic.NewUserMessage(anthropic.NewTextBlock(req.Input))},
		OutputConfig: anthropic.OutputConfigParam{
			Effort: anthropic.OutputConfigEffortMedium,
			Format: anthropic.JSONOutputFormatParam{Schema: req.Schema},
		},
	})
	if err != nil {
		return nil, err
	}
	// Count before looking at the stop reason: discarded output can be billed too.
	usage.add(Usage{Calls: 1, Input: res.Usage.InputTokens, Output: res.Usage.OutputTokens})

	switch res.StopReason {
	case anthropic.StopReasonEndTurn:
	case anthropic.StopReasonRefusal:
		return nil, &RefusalError{Category: string(res.StopDetails.Category)}
	case anthropic.StopReasonMaxTokens:
		return nil, &TruncatedError{MaxTokens: maxTokens}
	case anthropic.StopReasonSchemaEnforcementFailed:
		return nil, &SchemaError{Reason: string(res.StopReason)}
	default:
		return nil, fmt.Errorf("unexpected stop reason %q", res.StopReason)
	}

	var out string
	for _, block := range res.Content {
		if t, ok := block.AsAny().(anthropic.TextBlock); ok {
			out = t.Text
		}
	}
	if err := checkRequired([]byte(out), req.Schema); err != nil {
		return nil, err
	}
	return json.RawMessage(out), nil
}
