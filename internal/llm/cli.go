package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

const cliTimeout = 5 * time.Minute

// CLI runs the claude command, which uses the login of Claude Code instead of
// an API key. The command makes its own requests and retries, so the stop
// reasons that API handles are not visible here.
type CLI struct {
	bin, model, version string
}

// NewCLI finds the command and asks for its version, so that a wrong path
// fails before any request.
func NewCLI(ctx context.Context, bin, model string) (*CLI, error) {
	path, err := exec.LookPath(bin)
	if err != nil {
		return nil, err
	}
	// Generate runs in another directory, where a relative path would not work.
	if path, err = filepath.Abs(path); err != nil {
		return nil, err
	}
	out, err := exec.CommandContext(ctx, path, "--version").Output()
	if err != nil {
		return nil, fmt.Errorf("%s --version: %w", path, err)
	}
	return &CLI{bin: path, model: model, version: strings.TrimSpace(string(out))}, nil
}

func (c *CLI) Version() string { return c.version }

func (c *CLI) Generate(ctx context.Context, req Request) (json.RawMessage, Usage, error) {
	schema, err := json.Marshal(req.Schema)
	if err != nil {
		return nil, Usage{}, err
	}
	ctx, cancel := context.WithTimeout(ctx, cliTimeout)
	defer cancel()
	// No tools, settings or CLAUDE.md, so that only the prompt and the schema
	// matter. The text goes through stdin to stay out of the process list.
	cmd := exec.CommandContext(ctx, c.bin, "-p",
		"--safe-mode", "--strict-mcp-config", "--tools", "", "--no-session-persistence",
		"--model", c.model, "--effort", "medium", "--system-prompt", req.System,
		"--output-format", "json", "--json-schema", string(schema))
	cmd.Dir = os.TempDir()
	cmd.Stdin = strings.NewReader(req.Input)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, runErr := cmd.Output()
	if ctx.Err() != nil {
		return nil, Usage{}, fmt.Errorf("claude: %w", ctx.Err())
	}
	raw, usage, err := parseCLI(out, req.Schema)
	if _, ok := errors.AsType[*SchemaError](err); runErr != nil && !ok {
		if err == nil {
			return nil, usage, fmt.Errorf("claude: %w: %s", runErr, strings.TrimSpace(stderr.String()))
		}
		return nil, usage, fmt.Errorf("claude: %w: %w: %s", runErr, err, strings.TrimSpace(stderr.String()))
	}
	return raw, usage, err
}

func parseCLI(out []byte, schema map[string]any) (json.RawMessage, Usage, error) {
	var res struct {
		IsError bool            `json:"is_error"`
		Subtype string          `json:"subtype"`
		Result  string          `json:"result"`
		Output  json.RawMessage `json:"structured_output"`
		Usage   struct {
			Input         int64 `json:"input_tokens"`
			CacheCreation int64 `json:"cache_creation_input_tokens"`
			CacheRead     int64 `json:"cache_read_input_tokens"`
			Output        int64 `json:"output_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(out, &res); err != nil {
		return nil, Usage{}, fmt.Errorf("output of claude: %w", err)
	}
	u := res.Usage
	usage := Usage{Calls: 1, Input: u.Input + u.CacheCreation + u.CacheRead, Output: u.Output}
	if res.Subtype == "error_max_structured_output_retries" {
		return nil, usage, &SchemaError{Reason: res.Subtype}
	}
	if res.IsError || res.Subtype != "success" {
		// Result has the message for the user, such as a missing login.
		return nil, usage, fmt.Errorf("claude failed (%s): %s", res.Subtype, res.Result)
	}
	if err := checkRequired(res.Output, schema); err != nil {
		return nil, usage, err
	}
	return res.Output, usage, nil
}
