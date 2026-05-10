package claudecode

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/vxcontrol/langchaingo/llms"
)

// renderSystemPrompt builds a strict system prompt that:
//   - lists every PentAGI-supplied tool with its JSON schema, and
//   - instructs Claude to emit tool calls as <tool_call …>{json}</tool_call>
//     rather than executing tools itself.
//
// This is the contract the parser relies on. Changing the envelope shape
// requires updating parser.parseToolCalls in lockstep.
func renderSystemPrompt(systemMessages []string, tools []llms.Tool) string {
	var b strings.Builder

	for _, sys := range systemMessages {
		if strings.TrimSpace(sys) == "" {
			continue
		}
		b.WriteString(sys)
		b.WriteString("\n\n")
	}

	if len(tools) == 0 {
		return strings.TrimRight(b.String(), "\n")
	}

	b.WriteString("---\n")
	b.WriteString("# Tool-use protocol\n\n")
	b.WriteString("You MUST NOT execute any tools yourself (Bash, Read, Edit, Glob, etc.). ")
	b.WriteString("All tool execution is handled by an external orchestrator. ")
	b.WriteString("To request a tool invocation, emit one or more lines that match this exact format:\n\n")
	b.WriteString("    <tool_call name=\"TOOL_NAME\">{JSON_ARGUMENTS}</tool_call>\n\n")
	b.WriteString("Rules:\n")
	b.WriteString("- TOOL_NAME must be one of the tools defined below.\n")
	b.WriteString("- JSON_ARGUMENTS must be valid JSON conforming to that tool's parameter schema.\n")
	b.WriteString("- Place each <tool_call …></tool_call> on its own line, with no surrounding code fences.\n")
	b.WriteString("- You may emit zero, one, or multiple <tool_call> blocks per response.\n")
	b.WriteString("- After requesting tools, stop generating; the orchestrator will reply with the results.\n")
	b.WriteString("- Do not narrate the tool call as prose; emit the envelope directly.\n\n")
	b.WriteString("# Available tools\n\n")
	for i, t := range tools {
		if t.Function == nil {
			continue
		}
		b.WriteString(fmt.Sprintf("## %d. %s\n", i+1, t.Function.Name))
		if t.Function.Description != "" {
			b.WriteString(t.Function.Description)
			b.WriteString("\n")
		}
		if t.Function.Parameters != nil {
			schema, err := json.MarshalIndent(t.Function.Parameters, "", "  ")
			if err == nil {
				b.WriteString("Parameters schema:\n```json\n")
				b.Write(schema)
				b.WriteString("\n```\n")
			}
		}
		b.WriteString("\n")
	}

	return strings.TrimRight(b.String(), "\n")
}

// renderConversation collapses the multi-message chain into a single textual
// prompt. We use coarse role markers because Claude Code's `claude -p` takes
// a single prompt argument; it does not accept multi-turn structured input.
//
// Returns the system text (concatenated system messages) and the user-facing
// prompt body separately so the caller can pass them to claude via
// `--append-system-prompt` and the prompt argument respectively.
func renderConversation(chain []llms.MessageContent) (systemText []string, body string) {
	var b strings.Builder

	for _, msg := range chain {
		switch msg.Role {
		case llms.ChatMessageTypeSystem:
			systemText = append(systemText, partsAsText(msg.Parts))
			continue
		case llms.ChatMessageTypeHuman:
			b.WriteString("\n## User\n\n")
			b.WriteString(partsAsText(msg.Parts))
			b.WriteString("\n")
		case llms.ChatMessageTypeAI:
			b.WriteString("\n## Assistant\n\n")
			b.WriteString(partsAsText(msg.Parts))
			// Materialize prior tool calls back into the envelope so Claude
			// sees the conversation history in its own format.
			for _, part := range msg.Parts {
				if tc, ok := part.(llms.ToolCall); ok && tc.FunctionCall != nil {
					fmt.Fprintf(&b, "\n<tool_call name=%q>%s</tool_call>",
						tc.FunctionCall.Name, tc.FunctionCall.Arguments)
				}
			}
			b.WriteString("\n")
		case llms.ChatMessageTypeTool:
			b.WriteString("\n## Tool result\n\n")
			for _, part := range msg.Parts {
				if tr, ok := part.(llms.ToolCallResponse); ok {
					fmt.Fprintf(&b, "Tool: %s\n%s\n", tr.Name, tr.Content)
				}
			}
		}
	}

	body = strings.TrimSpace(b.String())
	if body == "" {
		body = "(continue)"
	}
	return systemText, body
}

func partsAsText(parts []llms.ContentPart) string {
	var sb strings.Builder
	for _, part := range parts {
		switch p := part.(type) {
		case llms.TextContent:
			sb.WriteString(p.Text)
		case llms.ToolCallResponse:
			fmt.Fprintf(&sb, "%s\n", p.Content)
		}
	}
	return sb.String()
}
