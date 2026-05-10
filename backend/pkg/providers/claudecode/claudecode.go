// Package claudecode implements a PentAGI LLM provider that routes calls
// through the `claude` CLI (https://docs.claude.com/claude-code) running
// inside an isolated, per-token Docker container.
//
// Authentication uses an OAuth token produced by `claude setup-token`,
// which is bound to the operator's Claude.ai Pro/Max subscription. The
// token is injected as CLAUDE_CODE_OAUTH_TOKEN into the sandbox container
// at start-up; it is never written to disk on the host or to the image.
//
// PentAGI's tools are NOT exposed to Claude Code via MCP. Instead, the
// agent loop renders tool definitions into the system prompt and asks
// Claude to emit `<tool_call …>…</tool_call>` envelopes; the parser
// extracts those and returns them as `llms.ToolCall`s. Claude Code's
// own built-in tools are disabled via `--disallowedTools "*"` so the
// CLI is effectively a thin authentication shim around the LLM.
package claudecode

import (
	"context"
	"embed"
	"fmt"

	"pentagi/pkg/config"
	"pentagi/pkg/docker"
	"pentagi/pkg/providers/pconfig"
	"pentagi/pkg/providers/provider"
	"pentagi/pkg/templates"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

//go:embed config.yml models.yml
var configFS embed.FS

// ClaudeCodeAgentModel is the default headline model used by the CLI when
// no per-agent override is configured. Operators can override per-agent
// in config.yml; the CLI itself reads ANTHROPIC_MODEL to switch.
const ClaudeCodeAgentModel = "claude-sonnet-4-5"

// ClaudeCodeToolCallIDTemplate matches Anthropic's native tool_use ID shape.
// PentAGI's chain restoration logic uses this template to round-trip tool
// call IDs across persistence; keeping the same shape avoids per-provider
// special-casing elsewhere.
const ClaudeCodeToolCallIDTemplate = "toolu_{r:24:b}"

func BuildProviderConfig(configData []byte) (*pconfig.ProviderConfig, error) {
	defaultOptions := []llms.CallOption{
		llms.WithModel(ClaudeCodeAgentModel),
		llms.WithTemperature(1.0),
		llms.WithN(1),
		llms.WithMaxTokens(8192),
	}
	return pconfig.LoadConfigData(configData, defaultOptions)
}

func DefaultProviderConfig() (*pconfig.ProviderConfig, error) {
	configData, err := configFS.ReadFile("config.yml")
	if err != nil {
		return nil, err
	}
	return BuildProviderConfig(configData)
}

func DefaultModels() (pconfig.ModelsConfig, error) {
	configData, err := configFS.ReadFile("models.yml")
	if err != nil {
		return nil, err
	}
	return pconfig.LoadModelsConfigData(configData)
}

type claudeCodeProvider struct {
	cfg            *config.Config
	docker         docker.DockerClient
	pool           *containerPool
	models         pconfig.ModelsConfig
	providerName   provider.ProviderName
	providerConfig *pconfig.ProviderConfig
	oauthToken     string
}

// New constructs a provider. The pool is shared across all flows that use
// the same OAuth token, keyed by sha256(token).
func New(
	cfg *config.Config,
	dc docker.DockerClient,
	providerName provider.ProviderName,
	providerConfig *pconfig.ProviderConfig,
) (provider.Provider, error) {
	if cfg == nil {
		return nil, fmt.Errorf("config is required")
	}
	if dc == nil {
		return nil, fmt.Errorf("docker client is required")
	}

	models, err := DefaultModels()
	if err != nil {
		return nil, err
	}

	warnEmbeddings(cfg)

	return &claudeCodeProvider{
		cfg:            cfg,
		docker:         dc,
		pool:           newContainerPool(cfg, dc),
		models:         models,
		providerName:   providerName,
		providerConfig: providerConfig,
		oauthToken:     cfg.ClaudeCodeOAuthToken,
	}, nil
}

func (p *claudeCodeProvider) Type() provider.ProviderType { return provider.ProviderClaudeCode }
func (p *claudeCodeProvider) Name() provider.ProviderName { return p.providerName }
func (p *claudeCodeProvider) GetRawConfig() []byte        { return p.providerConfig.GetRawConfig() }
func (p *claudeCodeProvider) GetProviderConfig() *pconfig.ProviderConfig {
	return p.providerConfig
}

func (p *claudeCodeProvider) GetPriceInfo(opt pconfig.ProviderOptionsType) *pconfig.PriceInfo {
	return p.providerConfig.GetPriceInfoForType(opt)
}

func (p *claudeCodeProvider) GetModels() pconfig.ModelsConfig { return p.models }

func (p *claudeCodeProvider) Model(opt pconfig.ProviderOptionsType) string {
	model := ClaudeCodeAgentModel
	opts := llms.CallOptions{Model: &model}
	for _, option := range p.providerConfig.GetOptionsForType(opt) {
		option(&opts)
	}
	return opts.GetModel()
}

func (p *claudeCodeProvider) ModelWithPrefix(opt pconfig.ProviderOptionsType) string {
	return p.Model(opt)
}

func (p *claudeCodeProvider) Call(
	ctx context.Context,
	opt pconfig.ProviderOptionsType,
	prompt string,
) (string, error) {
	chain := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}
	resp, err := p.callRaw(ctx, opt, chain, nil, nil)
	if err != nil {
		return "", err
	}
	if len(resp.Choices) == 0 {
		return "", fmt.Errorf("empty response from claude code")
	}
	return resp.Choices[0].Content, nil
}

func (p *claudeCodeProvider) CallEx(
	ctx context.Context,
	opt pconfig.ProviderOptionsType,
	chain []llms.MessageContent,
	streamCb streaming.Callback,
) (*llms.ContentResponse, error) {
	return provider.WrapGenerateContent(
		ctx, p, opt,
		func(ctx context.Context, messages []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
			return p.callRaw(ctx, opt, messages, nil, streamCb)
		},
		chain,
		p.providerConfig.GetOptionsForType(opt)...,
	)
}

func (p *claudeCodeProvider) CallWithTools(
	ctx context.Context,
	opt pconfig.ProviderOptionsType,
	chain []llms.MessageContent,
	tools []llms.Tool,
	streamCb streaming.Callback,
) (*llms.ContentResponse, error) {
	return provider.WrapGenerateContent(
		ctx, p, opt,
		func(ctx context.Context, messages []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
			return p.callRaw(ctx, opt, messages, tools, streamCb)
		},
		chain,
		append([]llms.CallOption{llms.WithTools(tools)}, p.providerConfig.GetOptionsForType(opt)...)...,
	)
}

// GetUsage maps the keys our parser populates onto the standard CallUsage
// fields. We use the same key names (PromptTokens/CompletionTokens/...) as
// pconfig.CallUsage.Fill expects so users see consistent token accounting.
func (p *claudeCodeProvider) GetUsage(info map[string]any) pconfig.CallUsage {
	return pconfig.NewCallUsage(info)
}

func (p *claudeCodeProvider) GetToolCallIDTemplate(
	ctx context.Context,
	prompter templates.Prompter,
) (string, error) {
	return provider.DetermineToolCallIDTemplate(
		ctx, p, pconfig.OptionsTypeSimple, prompter, ClaudeCodeToolCallIDTemplate,
	)
}
