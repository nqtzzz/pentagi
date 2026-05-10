# Sandbox image for routing PentAGI's LLM calls through the `claude` CLI
# (Claude Code) authenticated with a personal OAuth token.
#
# The image is intentionally minimal. The OAuth token is injected at
# container start via CLAUDE_CODE_OAUTH_TOKEN; it must never be baked in.
FROM node:23-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

# Install the Claude Code CLI globally. Pin a major-version range to avoid
# silent breakage when a major bump changes the CLI surface.
RUN npm install -g @anthropic-ai/claude-code@^2

# Drop privileges. Container must be writable under /home/claude so the CLI
# can manage its on-disk state (config dir, sessions, etc.).
RUN useradd -m -u 1000 -s /bin/bash claude
USER claude
WORKDIR /home/claude

# Keep the container alive; PentAGI exec's `claude -p` invocations into it.
ENTRYPOINT ["sleep", "infinity"]
