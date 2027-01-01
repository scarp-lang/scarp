//! Source-relative, bounded lexical token reuse.
//!
//! Never use cached absolute source-map spans. A fresh module discovery assigns
//! new byte bases, so all retained tokens use offsets local to their own file.
//! Parser and semantic validation still run even on a successful token hit.

use crate::{
    diagnostics::Diagnostic,
    lexer::{self, Token},
};
use std::{borrow::Cow, collections::VecDeque};

/// Logical resource limits; neither source bytes nor token counts measure
/// allocator overhead or decoded token-string capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenCacheLimits {
    pub max_entries: usize,
    pub max_source_bytes: usize,
    pub max_identity_bytes: usize,
    pub max_tokens: usize,
}
impl Default for TokenCacheLimits {
    fn default() -> Self {
        Self {
            max_entries: 128,
            max_source_bytes: 8 * 1024 * 1024,
            max_identity_bytes: 1024 * 1024,
            max_tokens: 1_000_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenCacheStats {
    pub entries: usize,
    pub retained_source_bytes: usize,
    pub retained_identity_bytes: usize,
    pub retained_tokens: usize,
    pub hits: u64,
    pub misses: u64,
    pub bypasses: u64,
    pub evictions: u64,
}

#[derive(Debug)]
struct TokenEntry {
    identity: String,
    source: String,
    tokens: Vec<Token>,
}

/// Explicit owner of successful lexing results, independently bounded by
/// source bytes, token count and file entries. Replacement is deterministic
/// FIFO; a hit never changes eviction order. No external I/O or global state.
///
/// An entry can be reused by a different trusted loader only when its source
/// identity AND exact source bytes match. Lexing is independent of canonical
/// root, file label, module graph depth, importer aliases and syntax budgets.
/// Reusing tokens does not skip any validation performed by later phases.
#[derive(Debug)]
pub struct TokenCache {
    limits: TokenCacheLimits,
    entries: VecDeque<TokenEntry>,
    bytes: usize,
    identity_bytes: usize,
    tokens: usize,
    hits: u64,
    misses: u64,
    bypasses: u64,
    evictions: u64,
}
impl TokenCache {
    pub fn new(limits: TokenCacheLimits) -> Self {
        Self {
            limits,
            entries: VecDeque::new(),
            bytes: 0,
            identity_bytes: 0,
            tokens: 0,
            hits: 0,
            misses: 0,
            bypasses: 0,
            evictions: 0,
        }
    }

    /// Set the retention limits and evict oldest entries until all four limits fit.
    /// Historical hit/miss counters and previously returned snapshots are preserved.
    pub fn set_limits(&mut self, limits: TokenCacheLimits) {
        self.limits = limits;
        self.trim_to(limits);
    }

    /// Current limits on cached source-relative tokens.
    pub fn limits(&self) -> TokenCacheLimits {
        self.limits
    }

    fn trim_to(&mut self, limits: TokenCacheLimits) {
        while self.entries.len() > limits.max_entries
            || self.bytes > limits.max_source_bytes
            || self.identity_bytes > limits.max_identity_bytes
            || self.tokens > limits.max_tokens
        {
            let old = self
                .entries
                .pop_front()
                .expect("excess retention implies a nonempty cache");
            self.bytes -= old.source.len();
            self.identity_bytes -= old.identity.len();
            self.tokens -= old.tokens.len();
            self.evictions = self.evictions.saturating_add(1);
        }
    }

    pub fn stats(&self) -> TokenCacheStats {
        TokenCacheStats {
            entries: self.entries.len(),
            retained_source_bytes: self.bytes,
            retained_identity_bytes: self.identity_bytes,
            retained_tokens: self.tokens,
            hits: self.hits,
            misses: self.misses,
            bypasses: self.bypasses,
            evictions: self.evictions,
        }
    }

    pub fn clear(&mut self) {
        self.evictions = self.evictions.saturating_add(self.entries.len() as u64);
        self.entries.clear();
        self.bytes = 0;
        self.identity_bytes = 0;
        self.tokens = 0;
    }

    /// Drop only token entries for an exact resolved loader identity.
    /// Retention counters are decremented for every matching source version;
    /// survivors keep their original FIFO order.
    ///
    /// This is not secure erasure, nor proof the current source has changed.
    pub fn evict_identity(&mut self, identity: &str) -> usize {
        self.evict_matching_identity(|candidate| candidate == identity)
    }

    pub(super) fn evict_matching_identity(
        &mut self,
        mut matches: impl FnMut(&str) -> bool,
    ) -> usize {
        let mut removed = 0usize;
        let mut source_bytes = 0usize;
        let mut identity_bytes = 0usize;
        let mut tokens = 0usize;
        self.entries.retain(|entry| {
            if matches(&entry.identity) {
                removed += 1;
                source_bytes += entry.source.len();
                identity_bytes += entry.identity.len();
                tokens += entry.tokens.len();
                false
            } else {
                true
            }
        });
        self.bytes -= source_bytes;
        self.identity_bytes -= identity_bytes;
        self.tokens -= tokens;
        self.evictions = self.evictions.saturating_add(removed as u64);
        removed
    }

    /// Borrow retained source-relative tokens or return an owned token vector
    /// if this source bypasses retention. The caller must not mutate cached
    /// spans; failed lexing diagnostics are source-relative as well.
    ///
    /// Lexical errors are NEVER cached. A syntactically invalid but lexically
    /// valid source may retain tokens, but still must run the parser anew.
    pub(crate) fn lex(
        &mut self,
        identity: &str,
        source: &str,
    ) -> Result<Cow<'_, [Token]>, Diagnostic> {
        if let Some(hit) = self
            .entries
            .iter()
            .position(|entry| entry.identity == identity && entry.source == source)
        {
            self.hits = self.hits.saturating_add(1);
            return Ok(Cow::Borrowed(&self.entries[hit].tokens));
        }

        // No result is cached on lex errors; every invocation gets its own
        // compiler-provided failure location.
        let tokens = lexer::lex(source)?;
        self.misses = self.misses.saturating_add(1);

        if self.limits.max_entries == 0
            || source.len() > self.limits.max_source_bytes
            || identity.len() > self.limits.max_identity_bytes
            || tokens.len() > self.limits.max_tokens
        {
            self.bypasses = self.bypasses.saturating_add(1);
            return Ok(Cow::Owned(tokens));
        }

        // Failure to reserve a cache entry must not invalidate good source.
        if self.entries.try_reserve(1).is_err() {
            self.bypasses = self.bypasses.saturating_add(1);
            return Ok(Cow::Owned(tokens));
        }

        // An individually admissible entry leaves this much room for older snapshots.
        self.trim_to(TokenCacheLimits {
            max_entries: self.limits.max_entries - 1,
            max_source_bytes: self.limits.max_source_bytes - source.len(),
            max_identity_bytes: self.limits.max_identity_bytes - identity.len(),
            max_tokens: self.limits.max_tokens - tokens.len(),
        });

        self.bytes += source.len();
        self.identity_bytes += identity.len();
        self.tokens += tokens.len();
        self.entries.push_back(TokenEntry {
            identity: identity.to_owned(),
            source: source.to_owned(),
            tokens,
        });
        Ok(Cow::Borrowed(&self.entries.back().unwrap().tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_tokens_borrow_the_original_lexical_payload_on_miss_and_hit() {
        let mut cache = TokenCache::new(TokenCacheLimits::default());
        let text = "bind some_identifier = \"test λ\";";
        let address = match cache.lex("main.srp", text).unwrap() {
            Cow::Borrowed(tokens) => tokens.as_ptr(),
            Cow::Owned(_) => panic!("admitted miss should move tokens into the cache"),
        };
        match cache.lex("main.srp", text).unwrap() {
            Cow::Borrowed(tokens) => assert_eq!(tokens.as_ptr(), address),
            Cow::Owned(_) => panic!("an exact hit should not copy cached tokens"),
        }
        assert_eq!((cache.stats().hits, cache.stats().misses), (1, 1));
        let edited = "bind some_identifier = \"test 😀\";";
        assert_ne!(cache.lex("main.srp", edited).unwrap().as_ptr(), address);
        assert_eq!(cache.stats().entries, 2);
    }

    #[test]
    fn lexical_bypass_owns_tokens_and_failures_do_not_publish() {
        let mut cache = TokenCache::new(TokenCacheLimits {
            max_tokens: 0,
            ..TokenCacheLimits::default()
        });
        assert!(matches!(
            cache.lex("main.srp", "print(1);").unwrap(),
            Cow::Owned(_)
        ));
        let after_bypass = cache.stats();
        assert!(cache.lex("main.srp", "\"no end").is_err());
        assert_eq!(cache.stats(), after_bypass);
        assert_eq!(
            (
                after_bypass.entries,
                after_bypass.misses,
                after_bypass.bypasses
            ),
            (0, 1, 1)
        );
    }
}
