package llm

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/anthropics/anthropic-sdk-go/v2"
)

// API calls the Claude API.
type API struct {
	Client anthropic.Client
	Model  string
}

func (a *API) Version() string { return "anthropic-sdk-go" }

func (a *API) Generate(ctx context.Context, req Request) (json.RawMessage, Usage, error) {
	res, err := a.Client.Messages.New(ctx, anthropic.MessageNewParams{
		Model:     anthropic.Model(a.Model),
		MaxTokens: req.maxTokens,
		System:    []anthropic.TextBlockParam{{Text: req.System}},
		Messages:  []anthropic.MessageParam{anthropic.NewUserMessage(anthropic.NewTextBlock(req.Input))},
		OutputConfig: anthropic.OutputConfigParam{
			Effort: anthropic.OutputConfigEffortMedium,
			Format: anthropic.JSONOutputFormatParam{Schema: req.Schema},
		},
	})
	if err != nil {
		return nil, Usage{}, err
	}
	// Every return below has the usage: discarded output can be billed too.
	usage := Usage{Calls: 1, Input: res.Usage.InputTokens, Output: res.Usage.OutputTokens}

	switch res.StopReason {
	case anthropic.StopReasonEndTurn:
	case anthropic.StopReasonRefusal:
		return nil, usage, &RefusalError{Category: string(res.StopDetails.Category)}
	case anthropic.StopReasonMaxTokens:
		return nil, usage, &TruncatedError{MaxTokens: req.maxTokens}
	case anthropic.StopReasonSchemaEnforcementFailed:
		return nil, usage, &SchemaError{Reason: string(res.StopReason)}
	default:
		return nil, usage, fmt.Errorf("unexpected stop reason %q", res.StopReason)
	}

	var out string
	for _, block := range res.Content {
		if t, ok := block.AsAny().(anthropic.TextBlock); ok {
			out = t.Text
		}
	}
	if err := checkRequired([]byte(out), req.Schema); err != nil {
		return nil, usage, err
	}
	return json.RawMessage(out), usage, nil
}
