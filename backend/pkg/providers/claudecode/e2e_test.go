//go:build claudecode_e2e
// +build claudecode_e2e

// End-to-end tests for the claudecode provider that drive the real
// `claude` CLI on the host (bypassing the Docker sandbox layer that
// production uses). Gated by the `claudecode_e2e` build tag so a normal
// `go test ./...` run skips them.
//
// To run:
//
//	CLAUDE_CODE_OAUTH_TOKEN='…' go test -tags claudecode_e2e \
//	    -run TestE2E ./pkg/providers/claudecode -v -count=1
//
// These tests validate the contract that production depends on:
//   - the system-prompt envelope template makes Claude emit `<tool_call …>`
//     instead of trying to invoke its built-in tools (which we disable);
//   - `parseStream` correctly demuxes `stream-json` lines into text +
//     llms.ToolCall on real LLM output;
//   - usage tokens populate the GenerationInfo map.
package claudecode

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

// runCLI spawns `claude -p` with the same flag set the production exec.go uses,
// pipes the chain through stdin (we render via our own prompt code), and
// returns the parsed response.
func runCLI(t *testing.T, chain []llms.MessageContent, tools []llms.Tool) *llms.ContentResponse {
	t.Helper()

	token := os.Getenv("CLAUDE_CODE_OAUTH_TOKEN")
	if token == "" {
		t.Skip("CLAUDE_CODE_OAUTH_TOKEN not set; skipping e2e test")
	}

	systemMsgs, body := renderConversation(chain)
	systemPrompt := renderSystemPrompt(systemMsgs, tools)

	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()

	// Note: we pass the prompt body as an argument here for simplicity in
	// the test harness. Production stages it as a file inside the container
	// to avoid command-line size limits; both paths drive the same CLI.
	args := []string{
		"-p", body,
		"--output-format", "stream-json",
		"--include-partial-messages",
		"--verbose",
		"--disallowedTools", strings.Join(builtinTools, ","),
		"--allowedTools", "",
		"--disable-slash-commands",
		"--append-system-prompt", systemPrompt,
		"--model", "claude-haiku-4-5",
	}
	cmd := exec.CommandContext(ctx, "claude", args...)
	cmd.Env = append(os.Environ(), "CLAUDE_CODE_OAUTH_TOKEN="+token)

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("StdoutPipe: %v", err)
	}
	cmd.Stderr = io.Discard

	if err := cmd.Start(); err != nil {
		t.Fatalf("start claude: %v", err)
	}

	cb := func(_ context.Context, c streaming.Chunk) error {
		return nil
	}
	resp, err := parseStream(ctx, stdout, cb,
		func() string { return fmt.Sprintf("toolu_%d", time.Now().UnixNano()) })

	if waitErr := cmd.Wait(); waitErr != nil && err == nil {
		err = fmt.Errorf("claude exited: %w", waitErr)
	}
	if err != nil {
		t.Fatalf("parseStream: %v", err)
	}
	return resp
}

func TestE2EPlainText(t *testing.T) {
	resp := runCLI(t, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "Reply with the single word: pong"),
	}, nil)

	if len(resp.Choices) != 1 {
		t.Fatalf("expected 1 choice, got %d", len(resp.Choices))
	}
	got := strings.ToLower(strings.TrimSpace(resp.Choices[0].Content))
	if !strings.Contains(got, "pong") {
		t.Errorf("expected response to contain 'pong', got %q", got)
	}

	info := resp.Choices[0].GenerationInfo
	if info["PromptTokens"].(int64) <= 0 {
		t.Errorf("expected non-zero PromptTokens, got %v", info["PromptTokens"])
	}
	if info["CompletionTokens"].(int64) <= 0 {
		t.Errorf("expected non-zero CompletionTokens, got %v", info["CompletionTokens"])
	}
	t.Logf("usage: in=%v out=%v cacheR=%v cacheW=%v",
		info["PromptTokens"], info["CompletionTokens"],
		info["CacheReadInputTokens"], info["CacheCreationInputTokens"])
	t.Logf("response: %q", resp.Choices[0].Content)
}

// pentagiTools defines a slim approximation of PentAGI's real tool surface
// so we can validate the envelope contract against multiple tool shapes.
// These mirror tools/terminal.go, tools/search.go, tools/file.go, and the
// finalize tool that the primary agent emits at the end of a flow.
func pentagiTools() []llms.Tool {
	return []llms.Tool{
		{Type: "function", Function: &llms.FunctionDefinition{
			Name:        "terminal",
			Description: "Execute a shell command in the target sandbox container and return its stdout/stderr.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"input":     map[string]any{"type": "string", "description": "The shell command to execute"},
					"container": map[string]any{"type": "string", "description": "Container ID; omit for the default flow container"},
				},
				"required": []string{"input"},
			},
		}},
		{Type: "function", Function: &llms.FunctionDefinition{
			Name:        "search_web",
			Description: "Search the web for security-relevant information (CVEs, exploit PoCs, vendor advisories).",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":  map[string]any{"type": "string"},
					"engine": map[string]any{"type": "string", "enum": []string{"google", "duckduckgo", "tavily"}},
				},
				"required": []string{"query"},
			},
		}},
		{Type: "function", Function: &llms.FunctionDefinition{
			Name:        "store_memory",
			Description: "Persist a finding into long-term memory for cross-flow recall.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"key":   map[string]any{"type": "string"},
					"value": map[string]any{"type": "string"},
					"tags":  map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
				},
				"required": []string{"key", "value"},
			},
		}},
		{Type: "function", Function: &llms.FunctionDefinition{
			Name:        "finalize",
			Description: "Submit the final report when the task is complete.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"summary": map[string]any{"type": "string"},
					"success": map[string]any{"type": "boolean"},
				},
				"required": []string{"summary", "success"},
			},
		}},
	}
}

func TestE2EToolCallTerminal(t *testing.T) {
	resp := runCLI(t, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem,
			"You are a security operations agent. Use the provided tools to accomplish tasks. Respond only with tool calls; no other text."),
		llms.TextParts(llms.ChatMessageTypeHuman,
			"List the running processes on the target. Use the terminal tool with `ps aux`."),
	}, pentagiTools())

	choice := resp.Choices[0]
	t.Logf("text: %q", choice.Content)
	for i, tc := range choice.ToolCalls {
		t.Logf("tool[%d]: name=%s args=%s id=%s",
			i, tc.FunctionCall.Name, tc.FunctionCall.Arguments, tc.ID)
	}

	if len(choice.ToolCalls) == 0 {
		t.Fatalf("expected at least one tool call, got 0; text was %q", choice.Content)
	}
	tc := choice.ToolCalls[0]
	if tc.FunctionCall.Name != "terminal" {
		t.Errorf("expected terminal tool, got %s", tc.FunctionCall.Name)
	}
	if !strings.Contains(tc.FunctionCall.Arguments, "ps aux") {
		t.Errorf("expected `ps aux` in args, got %q", tc.FunctionCall.Arguments)
	}
	if tc.ID == "" {
		t.Errorf("tool call ID should be populated by parser")
	}
}

func TestE2EToolCallSearch(t *testing.T) {
	resp := runCLI(t, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem,
			"You are a vulnerability researcher. Use only the provided tools."),
		llms.TextParts(llms.ChatMessageTypeHuman,
			"Find recent CVEs for OpenSSL 3.x. Use search_web."),
	}, pentagiTools())

	choice := resp.Choices[0]
	t.Logf("text: %q", choice.Content)
	for i, tc := range choice.ToolCalls {
		t.Logf("tool[%d]: name=%s args=%s", i, tc.FunctionCall.Name, tc.FunctionCall.Arguments)
	}

	if len(choice.ToolCalls) == 0 {
		t.Fatalf("expected at least one tool call, got 0; text was %q", choice.Content)
	}
	if choice.ToolCalls[0].FunctionCall.Name != "search_web" {
		t.Errorf("expected search_web tool, got %s", choice.ToolCalls[0].FunctionCall.Name)
	}
	if !strings.Contains(strings.ToLower(choice.ToolCalls[0].FunctionCall.Arguments), "openssl") {
		t.Errorf("expected `openssl` in args, got %q", choice.ToolCalls[0].FunctionCall.Arguments)
	}
}

func TestE2EMultipleToolCalls(t *testing.T) {
	resp := runCLI(t, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem,
			"You are a security agent. Use the provided tools."),
		llms.TextParts(llms.ChatMessageTypeHuman,
			"Two tasks: (1) run `whoami` via terminal, then (2) call finalize with summary=\"checked identity\" and success=true. Emit both tool calls in the same response."),
	}, pentagiTools())

	choice := resp.Choices[0]
	t.Logf("text: %q", choice.Content)
	for i, tc := range choice.ToolCalls {
		t.Logf("tool[%d]: name=%s args=%s", i, tc.FunctionCall.Name, tc.FunctionCall.Arguments)
	}

	if len(choice.ToolCalls) < 2 {
		t.Fatalf("expected at least 2 tool calls, got %d", len(choice.ToolCalls))
	}
	names := make(map[string]bool)
	for _, tc := range choice.ToolCalls {
		names[tc.FunctionCall.Name] = true
	}
	if !names["terminal"] {
		t.Errorf("expected terminal tool call")
	}
	if !names["finalize"] {
		t.Errorf("expected finalize tool call")
	}
}

func TestE2EConversationContinuation(t *testing.T) {
	// The flow loop's chain alternates assistant tool calls and tool
	// responses; verify Claude reads our serialized history correctly.
	resp := runCLI(t, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "You are a security agent."),
		llms.TextParts(llms.ChatMessageTypeHuman, "Check the system identity."),
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.TextContent{Text: "I'll check identity via terminal."},
				llms.ToolCall{
					ID:           "toolu_prev",
					Type:         "function",
					FunctionCall: &llms.FunctionCall{Name: "terminal", Arguments: `{"input":"id"}`},
				},
			},
		},
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{Name: "terminal", Content: "uid=0(root) gid=0(root) groups=0(root)"},
			},
		},
		llms.TextParts(llms.ChatMessageTypeHuman, "Now finalize the task with that finding."),
	}, pentagiTools())

	choice := resp.Choices[0]
	t.Logf("text: %q", choice.Content)
	for i, tc := range choice.ToolCalls {
		t.Logf("tool[%d]: name=%s args=%s", i, tc.FunctionCall.Name, tc.FunctionCall.Arguments)
	}

	if len(choice.ToolCalls) == 0 {
		t.Fatalf("expected a finalize tool call, got 0; text=%q", choice.Content)
	}
	tc := choice.ToolCalls[0]
	if tc.FunctionCall.Name != "finalize" {
		t.Errorf("expected finalize, got %s", tc.FunctionCall.Name)
	}
	if !strings.Contains(strings.ToLower(tc.FunctionCall.Arguments), "root") {
		t.Errorf("expected the finalize summary to mention 'root' from prior tool result, got %q",
			tc.FunctionCall.Arguments)
	}
}
