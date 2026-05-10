package claudecode

import (
	"context"
	"strings"
	"testing"

	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func TestExtractToolCalls(t *testing.T) {
	tests := []struct {
		name      string
		input     string
		wantText  string
		wantCount int
		wantNames []string
	}{
		{
			name:      "no tool calls",
			input:     "Just plain prose without any envelopes.",
			wantText:  "Just plain prose without any envelopes.",
			wantCount: 0,
		},
		{
			name:      "single tool call",
			input:     `Reasoning here. <tool_call name="terminal">{"cmd":"ls /etc"}</tool_call>`,
			wantText:  "Reasoning here.",
			wantCount: 1,
			wantNames: []string{"terminal"},
		},
		{
			name:      "multiple tool calls inline",
			input:     `<tool_call name="search">{"q":"a"}</tool_call><tool_call name="terminal">{"cmd":"b"}</tool_call>`,
			wantText:  "",
			wantCount: 2,
			wantNames: []string{"search", "terminal"},
		},
		{
			name:      "single quotes around name",
			input:     `<tool_call name='write_file'>{"path":"/x"}</tool_call>`,
			wantCount: 1,
			wantNames: []string{"write_file"},
		},
		{
			name:      "empty args become empty object",
			input:     `<tool_call name="ping"></tool_call>`,
			wantCount: 1,
			wantNames: []string{"ping"},
		},
	}

	id := func() string { return "toolu_test" }

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text, calls := extractToolCalls(tt.input, id)
			if len(calls) != tt.wantCount {
				t.Fatalf("got %d calls, want %d (calls=%+v)", len(calls), tt.wantCount, calls)
			}
			for i, name := range tt.wantNames {
				if calls[i].FunctionCall.Name != name {
					t.Errorf("call[%d].Name = %q, want %q", i, calls[i].FunctionCall.Name, name)
				}
				if calls[i].ID == "" {
					t.Errorf("call[%d].ID is empty", i)
				}
			}
			if tt.wantText != "" && !strings.Contains(text, tt.wantText) {
				t.Errorf("text = %q, want it to contain %q", text, tt.wantText)
			}
		})
	}
}

func TestExtractToolCallsEmptyArgs(t *testing.T) {
	_, calls := extractToolCalls(`<tool_call name="x"></tool_call>`, func() string { return "id" })
	if len(calls) != 1 {
		t.Fatalf("expected 1 call, got %d", len(calls))
	}
	if calls[0].FunctionCall.Arguments != "{}" {
		t.Errorf("empty body should yield {}, got %q", calls[0].FunctionCall.Arguments)
	}
}

func TestParseStream(t *testing.T) {
	// Two assistant deltas plus a result event with usage. Mirrors the
	// `claude --output-format stream-json` shape we expect from the CLI.
	input := strings.Join([]string{
		`{"type":"system","subtype":"init"}`,
		`{"type":"assistant","message":{"content":[{"type":"text","text":"Hello "}]}}`,
		`{"type":"assistant","message":{"content":[{"type":"text","text":"world"}],"usage":{"input_tokens":10,"output_tokens":2}}}`,
		`{"type":"result","subtype":"end_turn","usage":{"input_tokens":10,"output_tokens":2,"cache_read_input_tokens":3}}`,
	}, "\n")

	var streamed strings.Builder
	cb := func(_ context.Context, c streaming.Chunk) error {
		if c.Type == streaming.ChunkTypeText {
			streamed.WriteString(c.Content)
		}
		return nil
	}

	resp, err := parseStream(context.Background(), strings.NewReader(input), cb,
		func() string { return "toolu_x" })
	if err != nil {
		t.Fatalf("parseStream: %v", err)
	}
	if streamed.String() != "Hello world" {
		t.Errorf("streamed = %q, want %q", streamed.String(), "Hello world")
	}
	if len(resp.Choices) != 1 {
		t.Fatalf("expected 1 choice, got %d", len(resp.Choices))
	}
	if resp.Choices[0].Content != "Hello world" {
		t.Errorf("Content = %q, want %q", resp.Choices[0].Content, "Hello world")
	}
	if resp.Choices[0].StopReason != "end_turn" {
		t.Errorf("StopReason = %q, want end_turn", resp.Choices[0].StopReason)
	}

	info := resp.Choices[0].GenerationInfo
	if info["PromptTokens"].(int64) != 10 {
		t.Errorf("PromptTokens = %v, want 10", info["PromptTokens"])
	}
	if info["CompletionTokens"].(int64) != 2 {
		t.Errorf("CompletionTokens = %v, want 2", info["CompletionTokens"])
	}
	if info["CacheReadInputTokens"].(int64) != 3 {
		t.Errorf("CacheReadInputTokens = %v, want 3", info["CacheReadInputTokens"])
	}
}

func TestParseStreamWithToolCall(t *testing.T) {
	input := strings.Join([]string{
		`{"type":"assistant","message":{"content":[{"type":"text","text":"Need to inspect.\n<tool_call name=\"terminal\">{\"cmd\":\"ls\"}</tool_call>"}]}}`,
		`{"type":"result","subtype":"tool_use"}`,
	}, "\n")

	resp, err := parseStream(context.Background(), strings.NewReader(input), nil,
		func() string { return "toolu_abc" })
	if err != nil {
		t.Fatalf("parseStream: %v", err)
	}
	if len(resp.Choices[0].ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(resp.Choices[0].ToolCalls))
	}
	tc := resp.Choices[0].ToolCalls[0]
	if tc.FunctionCall.Name != "terminal" {
		t.Errorf("tool name = %q, want terminal", tc.FunctionCall.Name)
	}
	if tc.ID == "" {
		t.Errorf("tool call ID should be generated")
	}
	if !strings.Contains(resp.Choices[0].Content, "Need to inspect.") {
		t.Errorf("cleaned text should retain prose, got %q", resp.Choices[0].Content)
	}
	if strings.Contains(resp.Choices[0].Content, "<tool_call") {
		t.Errorf("cleaned text should not contain envelope, got %q", resp.Choices[0].Content)
	}
}
