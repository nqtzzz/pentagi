package claudecode

import (
	"strings"
	"testing"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestRenderSystemPromptNoTools(t *testing.T) {
	got := renderSystemPrompt([]string{"You are a pentester."}, nil)
	if !strings.Contains(got, "You are a pentester.") {
		t.Errorf("system text dropped: %q", got)
	}
	if strings.Contains(got, "tool_call") {
		t.Errorf("should not include tool-use protocol when no tools, got %q", got)
	}
}

func TestRenderSystemPromptWithTools(t *testing.T) {
	tools := []llms.Tool{{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "terminal",
			Description: "Run a shell command",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cmd": map[string]any{"type": "string"},
				},
				"required": []string{"cmd"},
			},
		},
	}}
	got := renderSystemPrompt(nil, tools)

	if !strings.Contains(got, "<tool_call name=\"TOOL_NAME\"") {
		t.Errorf("missing envelope template in system prompt")
	}
	if !strings.Contains(got, "terminal") {
		t.Errorf("missing tool name in system prompt")
	}
	if !strings.Contains(got, "Run a shell command") {
		t.Errorf("missing tool description")
	}
	if !strings.Contains(got, "Bash, Read, Edit") {
		t.Errorf("should explicitly disable Claude Code's built-in tools")
	}
}

func TestRenderConversation(t *testing.T) {
	chain := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "be terse"),
		llms.TextParts(llms.ChatMessageTypeHuman, "scan the box"),
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.TextContent{Text: "running terminal"},
				llms.ToolCall{
					ID:           "toolu_1",
					Type:         "function",
					FunctionCall: &llms.FunctionCall{Name: "terminal", Arguments: `{"cmd":"id"}`},
				},
			},
		},
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{Name: "terminal", Content: "uid=0"},
			},
		},
	}

	systemMsgs, body := renderConversation(chain)
	if len(systemMsgs) != 1 || systemMsgs[0] != "be terse" {
		t.Errorf("system messages = %v, want [\"be terse\"]", systemMsgs)
	}
	if !strings.Contains(body, "scan the box") {
		t.Errorf("user prompt missing in body: %q", body)
	}
	if !strings.Contains(body, "<tool_call name=\"terminal\">") {
		t.Errorf("prior tool call should be re-rendered in body for context: %q", body)
	}
	if !strings.Contains(body, "uid=0") {
		t.Errorf("tool result missing in body: %q", body)
	}
}
