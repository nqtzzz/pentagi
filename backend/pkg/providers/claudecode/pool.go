package claudecode

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sync"
	"time"

	"pentagi/pkg/config"
	"pentagi/pkg/docker"

	"github.com/sirupsen/logrus"
)

// session represents one running Claude Code container shared by all flows
// that authenticate with the same OAuth token. The session is created on
// first use and reused; an idle reaper goroutine evicts containers that
// have been unused for ClaudeCodeContainerTTL seconds.
type session struct {
	containerID string
	tokenHash   string
	lastUsed    time.Time
	mu          sync.Mutex
}

type containerPool struct {
	cfg    *config.Config
	docker docker.DockerClient

	mu       sync.Mutex
	sessions map[string]*session

	reaperOnce sync.Once
	stopReaper chan struct{}
}

func newContainerPool(cfg *config.Config, dc docker.DockerClient) *containerPool {
	return &containerPool{
		cfg:        cfg,
		docker:     dc,
		sessions:   make(map[string]*session),
		stopReaper: make(chan struct{}),
	}
}

func tokenHash(token string) string {
	if token == "" {
		return ""
	}
	sum := sha256.Sum256([]byte(token))
	return hex.EncodeToString(sum[:8]) // 16 hex chars: enough to disambiguate, short enough for container names
}

// acquire returns a running container for the given token, creating one if
// necessary. The returned session must be released after use.
func (p *containerPool) acquire(ctx context.Context, token string) (*session, error) {
	if token == "" {
		return nil, fmt.Errorf("claude code oauth token is not configured (set CLAUDE_CODE_OAUTH_TOKEN)")
	}

	hash := tokenHash(token)

	p.mu.Lock()
	s, ok := p.sessions[hash]
	if ok {
		p.mu.Unlock()
		s.mu.Lock()
		// Re-check container is alive; if not, drop and recreate below.
		if running, err := p.docker.IsContainerRunning(ctx, s.containerID); err == nil && running {
			s.lastUsed = time.Now()
			s.mu.Unlock()
			return s, nil
		}
		s.mu.Unlock()
		p.mu.Lock()
		// Stale entry: remove and fall through to create.
		delete(p.sessions, hash)
		_ = p.docker.RemoveAuxContainer(ctx, s.containerID)
	}

	// Reserve the slot under the pool lock so concurrent callers wait.
	placeholder := &session{tokenHash: hash}
	placeholder.mu.Lock()
	p.sessions[hash] = placeholder
	p.mu.Unlock()

	defer placeholder.mu.Unlock()

	containerName := fmt.Sprintf("pentagi-claudecode-%s", hash)
	env := []string{
		"CLAUDE_CODE_OAUTH_TOKEN=" + token,
		"NODE_OPTIONS=--max-old-space-size=512",
	}

	id, err := p.docker.RunAuxContainer(ctx, containerName, p.cfg.ClaudeCodeImage, env)
	if err != nil {
		p.mu.Lock()
		delete(p.sessions, hash)
		p.mu.Unlock()
		return nil, fmt.Errorf("failed to start claude code container: %w", err)
	}

	placeholder.containerID = id
	placeholder.lastUsed = time.Now()

	p.reaperOnce.Do(func() { go p.reapLoop() })

	logrus.WithFields(logrus.Fields{
		"container_id": id,
		"token_hash":   hash,
	}).Info("claudecode session container started")

	return placeholder, nil
}

func (p *containerPool) release(s *session) {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.lastUsed = time.Now()
	s.mu.Unlock()
}

// reapLoop evicts idle session containers. Runs once per pool, started lazily.
func (p *containerPool) reapLoop() {
	ttl := time.Duration(p.cfg.ClaudeCodeContainerTTL) * time.Second
	if ttl <= 0 {
		ttl = time.Hour
	}

	tick := time.NewTicker(ttl / 2)
	defer tick.Stop()

	for {
		select {
		case <-p.stopReaper:
			return
		case <-tick.C:
			p.evictIdle(ttl)
		}
	}
}

func (p *containerPool) evictIdle(ttl time.Duration) {
	now := time.Now()

	p.mu.Lock()
	stale := make([]*session, 0)
	for hash, s := range p.sessions {
		s.mu.Lock()
		idle := now.Sub(s.lastUsed)
		s.mu.Unlock()
		if idle > ttl {
			delete(p.sessions, hash)
			stale = append(stale, s)
		}
	}
	p.mu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	for _, s := range stale {
		if err := p.docker.RemoveAuxContainer(ctx, s.containerID); err != nil {
			logrus.WithError(err).WithField("container_id", s.containerID).
				Warn("failed to evict idle claudecode container")
		}
	}
}
