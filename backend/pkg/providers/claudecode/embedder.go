package claudecode

import (
	"sync"

	"pentagi/pkg/config"

	"github.com/sirupsen/logrus"
)

// warnEmbeddings emits a one-time advisory when the claudecode provider is
// active without a separate embeddings backend. Claude Code does not expose
// an embeddings API, so semantic memory and similarity search will be
// degraded unless the operator wires up another provider for embeddings.
//
// We do not silently fall back to OpenAI/etc. — that would leak request
// data to a third party the operator may not have authorized.
var warnOnce sync.Once

func warnEmbeddings(cfg *config.Config) {
	if cfg == nil {
		return
	}
	provider := cfg.EmbeddingProvider
	if provider != "" && provider != "none" {
		return // operator has configured a separate embeddings backend
	}
	warnOnce.Do(func() {
		logrus.Warn("claudecode provider has no embeddings API; set EMBEDDING_PROVIDER and EMBEDDING_KEY to enable semantic memory, otherwise leave EMBEDDING_PROVIDER=none to silence this warning")
	})
}
