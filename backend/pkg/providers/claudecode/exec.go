package claudecode

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"io"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"pentagi/pkg/providers/pconfig"
	"pentagi/pkg/templates"

	"github.com/docker/docker/api/types/container"
	"github.com/sirupsen/logrus"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

// builtinTools is the complete set of tools Claude Code v2.x ships with.
// We deny each one explicitly so the LLM is forced to emit our envelope
// instead of using its native tool surface. The list was captured from
// the CLI's `system.init` event in stream-json output; if Anthropic adds
// a new tool, this list must be updated and the e2e test will catch it.
var builtinTools = []string{
	"Task", "AskUserQuestion", "Bash", "BashOutput", "KillShell",
	"CronCreate", "CronDelete", "CronList",
	"Edit", "Write", "Read", "NotebookEdit",
	"Glob", "Grep",
	"EnterPlanMode", "ExitPlanMode",
	"EnterWorktree", "ExitWorktree",
	"Monitor",
	"PushNotification", "ScheduleWakeup",
	"Skill", "TaskOutput", "TaskStop",
	"TodoWrite", "ToolSearch",
	"WebFetch", "WebSearch",
	"SendUserMessage", "SlashCommand",
}

// callRaw runs one `claude -p` invocation against the per-token sandbox
// container, parses its stream-json output, and returns a synthesized
// llms.ContentResponse with content, tool calls, and usage populated.
func (p *claudeCodeProvider) callRaw(
	ctx context.Context,
	opt pconfig.ProviderOptionsType,
	chain []llms.MessageContent,
	tools []llms.Tool,
	streamCb streaming.Callback,
) (*llms.ContentResponse, error) {
	if p.oauthToken == "" {
		return nil, fmt.Errorf("CLAUDE_CODE_OAUTH_TOKEN is not configured")
	}

	timeout := time.Duration(p.cfg.ClaudeCodeCallTimeout) * time.Second
	if timeout <= 0 {
		timeout = 10 * time.Minute
	}
	callCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	sess, err := p.pool.acquire(callCtx, p.oauthToken)
	if err != nil {
		return nil, err
	}
	defer p.pool.release(sess)

	systemMsgs, body := renderConversation(chain)
	systemPrompt := renderSystemPrompt(systemMsgs, tools)

	// Stage prompt + system text as files inside the container so we don't
	// pass huge strings on the command line. Each call gets a unique scratch
	// dir to keep concurrent invocations on the same container isolated.
	scratch := fmt.Sprintf("/tmp/pentagi-call-%s", randHex(8))
	if err := stageFiles(callCtx, p, sess.containerID, scratch, map[string][]byte{
		"prompt.txt": []byte(body),
		"system.txt": []byte(systemPrompt),
	}); err != nil {
		return nil, fmt.Errorf("failed to stage call files: %w", err)
	}
	defer cleanupScratch(p, sess.containerID, scratch)

	model := p.Model(opt)

	// Disable every built-in tool we know about. Claude Code's
	// `--disallowedTools` flag matches literal tool names — there is no
	// wildcard. If we miss one and it gets added in a future CLI release,
	// Claude could ignore the system-prompt envelope contract and execute
	// against the sandbox container's filesystem directly. The empty
	// `--allowedTools` flag is the belt-and-suspenders backstop.
	disallowedTools := strings.Join(builtinTools, ",")

	cmd := []string{
		"sh", "-c",
		fmt.Sprintf(
			"cd %s && claude -p \"$(cat prompt.txt)\" "+
				"--output-format stream-json "+
				"--include-partial-messages "+
				"--verbose "+
				"--disallowedTools %s "+
				"--allowedTools '' "+
				"--disable-slash-commands "+
				"--append-system-prompt \"$(cat system.txt)\" "+
				"--model %q",
			scratch, disallowedTools, model,
		),
	}

	exec, err := p.docker.ContainerExecCreate(callCtx, sess.containerID, container.ExecOptions{
		AttachStdout: true,
		AttachStderr: true,
		Cmd:          cmd,
		Env: []string{
			"ANTHROPIC_MODEL=" + model,
			"CLAUDE_CODE_OAUTH_TOKEN=" + p.oauthToken,
		},
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create exec: %w", err)
	}

	att, err := p.docker.ContainerExecAttach(callCtx, exec.ID, container.ExecAttachOptions{})
	if err != nil {
		return nil, fmt.Errorf("failed to attach exec: %w", err)
	}
	defer att.Close()

	// Demux stdout/stderr from the hijacked stream. claude writes JSON to
	// stdout and human-readable progress/errors to stderr. We pipe stdout
	// into the parser and only read stderr for diagnostic messages on error.
	pr, pw := io.Pipe()
	var errBuf bytes.Buffer
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		defer pw.Close()
		// Docker exec uses a multiplexed stream when a TTY is not allocated:
		// 8-byte header per frame, header[0] = stream type (1=stdout, 2=stderr).
		header := make([]byte, 8)
		for {
			_, err := io.ReadFull(att.Reader, header)
			if err != nil {
				return
			}
			size := int64(header[4])<<24 | int64(header[5])<<16 | int64(header[6])<<8 | int64(header[7])
			if size == 0 {
				continue
			}
			switch header[0] {
			case 1: // stdout
				if _, err := io.CopyN(pw, att.Reader, size); err != nil {
					return
				}
			case 2: // stderr
				if _, err := io.CopyN(&errBuf, att.Reader, size); err != nil {
					return
				}
			default:
				if _, err := io.CopyN(io.Discard, att.Reader, size); err != nil {
					return
				}
			}
		}
	}()

	idGen := func() string {
		return templates.GenerateFromPattern(ClaudeCodeToolCallIDTemplate, "")
	}

	resp, parseErr := parseStream(callCtx, pr, streamCb, idGen)
	wg.Wait()

	inspect, _ := p.docker.ContainerExecInspect(callCtx, exec.ID)

	if parseErr != nil {
		return nil, fmt.Errorf("failed to parse claude output: %w (stderr: %s)",
			parseErr, truncate(errBuf.String(), 512))
	}
	if inspect.ExitCode != 0 {
		return nil, fmt.Errorf("claude exited with code %d: %s",
			inspect.ExitCode, truncate(errBuf.String(), 512))
	}

	logrus.WithFields(logrus.Fields{
		"model":    model,
		"toolcnt":  len(resp.Choices[0].ToolCalls),
		"text_len": len(resp.Choices[0].Content),
	}).Debug("claudecode call complete")

	return resp, nil
}

// stageFiles copies a small fileset into the container at dstDir using
// docker's CopyToContainer (TAR over stdin). dstDir is created if absent.
func stageFiles(
	ctx context.Context,
	p *claudeCodeProvider,
	containerID, dstDir string,
	files map[string][]byte,
) error {
	dc := p.docker
	mkdir, err := dc.ContainerExecCreate(ctx, containerID, container.ExecOptions{
		Cmd: []string{"mkdir", "-p", dstDir},
	})
	if err != nil {
		return err
	}
	att, err := dc.ContainerExecAttach(ctx, mkdir.ID, container.ExecAttachOptions{})
	if err != nil {
		return err
	}
	_, _ = io.Copy(io.Discard, att.Reader)
	att.Close()

	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	for name, data := range files {
		if err := tw.WriteHeader(&tar.Header{
			Name: filepath.Base(name),
			Mode: 0o600,
			Size: int64(len(data)),
		}); err != nil {
			return err
		}
		if _, err := tw.Write(data); err != nil {
			return err
		}
	}
	if err := tw.Close(); err != nil {
		return err
	}

	return dc.CopyToContainer(ctx, containerID, dstDir, &buf, container.CopyToContainerOptions{})
}

func cleanupScratch(p *claudeCodeProvider, containerID, dir string) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	dc := p.docker
	exec, err := dc.ContainerExecCreate(ctx, containerID, container.ExecOptions{
		Cmd: []string{"rm", "-rf", dir},
	})
	if err != nil {
		return
	}
	att, err := dc.ContainerExecAttach(ctx, exec.ID, container.ExecAttachOptions{})
	if err != nil {
		return
	}
	_, _ = io.Copy(io.Discard, att.Reader)
	att.Close()
}

func randHex(n int) string {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		return "00000000"
	}
	return hex.EncodeToString(b)
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
