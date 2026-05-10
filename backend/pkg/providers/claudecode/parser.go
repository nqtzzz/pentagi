package claudecode

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"regexp"
	"strings"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

// streamEvent is the shape of one line emitted by `claude --output-format stream-json`.
// Fields are intentionally generic: Claude Code's schema evolves and we only
// rely on a small subset.
type streamEvent struct {
	Type    string          `json:"type"`
	Subtype string          `json:"subtype,omitempty"`
	Message json.RawMessage `json:"message,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Usage   *streamUsage    `json:"usage,omitempty"`
	IsError bool            `json:"is_error,omitempty"`
}

type streamUsage struct {
	InputTokens              int64 `json:"input_tokens"`
	OutputTokens             int64 `json:"output_tokens"`
	CacheReadInputTokens     int64 `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int64 `json:"cache_creation_input_tokens"`
}

type assistantMessage struct {
	Content []assistantBlock `json:"content"`
	Usage   *streamUsage     `json:"usage,omitempty"`
}

type assistantBlock struct {
	Type string `json:"type"` // "text" | "thinking" | "tool_use"
	Text string `json:"text,omitempty"`
}

// toolCallRegex matches the envelope the system prompt asks Claude to emit.
// Tolerates single or double quotes around the name and arbitrary whitespace.
var toolCallRegex = regexp.MustCompile(`(?s)<tool_call\s+name=["']([^"']+)["']\s*>(.*?)</tool_call>`)

// parseStream consumes the JSON-lines output produced by `claude -p
// --output-format stream-json`, streaming text deltas through cb and
// returning the final response with extracted tool calls + usage.
func parseStream(
	ctx context.Context,
	r io.Reader,
	cb streaming.Callback,
	idGen func() string,
) (*llms.ContentResponse, error) {
	scanner := bufio.NewScanner(r)
	// stream-json lines can be large (full assistant message in one event)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)

	var (
		fullText   strings.Builder
		usage      streamUsage
		stopReason string
	)

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}

		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}

		var evt streamEvent
		if err := json.Unmarshal([]byte(line), &evt); err != nil {
			continue // tolerate non-JSON banner lines from the CLI
		}

		switch evt.Type {
		case "assistant":
			var msg assistantMessage
			if err := json.Unmarshal(evt.Message, &msg); err != nil {
				continue
			}
			for _, blk := range msg.Content {
				if blk.Type != "text" || blk.Text == "" {
					continue
				}
				fullText.WriteString(blk.Text)
				if cb != nil {
					if err := cb(ctx, streaming.Chunk{
						Type:    streaming.ChunkTypeText,
						Content: blk.Text,
					}); err != nil {
						return nil, err
					}
				}
			}
			if msg.Usage != nil {
				mergeUsage(&usage, msg.Usage)
			}
		case "result":
			if evt.Usage != nil {
				mergeUsage(&usage, evt.Usage)
			}
			stopReason = evt.Subtype
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}

	if cb != nil {
		_ = cb(ctx, streaming.Chunk{Type: streaming.ChunkTypeDone})
	}

	text := fullText.String()
	cleaned, toolCalls := extractToolCalls(text, idGen)

	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			Content:    cleaned,
			ToolCalls:  toolCalls,
			StopReason: stopReason,
			GenerationInfo: map[string]any{
				"PromptTokens":             usage.InputTokens,
				"CompletionTokens":         usage.OutputTokens,
				"CacheReadInputTokens":     usage.CacheReadInputTokens,
				"CacheCreationInputTokens": usage.CacheCreationInputTokens,
			},
		}},
	}, nil
}

func mergeUsage(dst, src *streamUsage) {
	if src.InputTokens > dst.InputTokens {
		dst.InputTokens = src.InputTokens
	}
	if src.OutputTokens > dst.OutputTokens {
		dst.OutputTokens = src.OutputTokens
	}
	if src.CacheReadInputTokens > dst.CacheReadInputTokens {
		dst.CacheReadInputTokens = src.CacheReadInputTokens
	}
	if src.CacheCreationInputTokens > dst.CacheCreationInputTokens {
		dst.CacheCreationInputTokens = src.CacheCreationInputTokens
	}
}

// extractToolCalls scans the assistant text for the <tool_call …></tool_call>
// envelope and converts each match into an llms.ToolCall. The cleaned text
// (with envelopes removed) is returned alongside.
//
// Malformed JSON arguments are passed through verbatim so the caller can
// surface them back as a tool error and let the next agent iteration retry.
func extractToolCalls(text string, idGen func() string) (string, []llms.ToolCall) {
	matches := toolCallRegex.FindAllStringSubmatchIndex(text, -1)
	if len(matches) == 0 {
		return text, nil
	}

	var (
		out   strings.Builder
		calls []llms.ToolCall
		last  int
	)

	for _, m := range matches {
		out.WriteString(text[last:m[0]])
		name := text[m[2]:m[3]]
		args := strings.TrimSpace(text[m[4]:m[5]])
		if args == "" {
			args = "{}"
		}
		calls = append(calls, llms.ToolCall{
			ID:   idGen(),
			Type: "function",
			FunctionCall: &llms.FunctionCall{
				Name:      name,
				Arguments: args,
			},
		})
		last = m[1]
	}
	out.WriteString(text[last:])

	return strings.TrimSpace(out.String()), calls
}
