//! Source-relative, bounded lexical token reuse.
//!
//! Never use cached absolute source-map spans. A fresh module discovery assigns
//! new byte bases, so all retained tokens use offsets local to their own file.
//! Parser and semantic validation still run even on a successful token hit.

use crate::{
    diagnostics::Diagnostic,
    lexer::{self, Token},
};
use std::{
    borrow::Cow,
    collections::{HashMap, VecDeque},
    sync::Arc,
};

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
    identity: Arc<str>,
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
    entries: VecDeque<Arc<TokenEntry>>,
    // Separate hit lookup from FIFO policy. Source comparison stays exact,
    // but only retained versions of the same canonical identity participate.
    versions: HashMap<Arc<str>, VecDeque<Arc<TokenEntry>>>,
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
            versions: HashMap::new(),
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
        self.trim_to(limits, None);
    }

    /// Current limits on cached source-relative tokens.
    pub fn limits(&self) -> TokenCacheLimits {
        self.limits
    }

    fn trim_to(&mut self, limits: TokenCacheLimits, preserve: Option<&str>) {
        while self.entries.len() > limits.max_entries
            || self.bytes > limits.max_source_bytes
            || self.identity_bytes > limits.max_identity_bytes
            || self.tokens > limits.max_tokens
        {
            let old = self
                .entries
                .pop_front()
                .expect("excess retention implies a nonempty cache");
            let identity = old.identity.as_ref();
            let versions = self.versions.get_mut(identity).expect("indexed entry");
            let first = versions.pop_front().expect("indexed oldest version");
            debug_assert!(Arc::ptr_eq(&old, &first));
            if versions.is_empty() && preserve != Some(identity) {
                self.versions.remove(identity);
            }
            self.account_eviction(&old);
        }
    }

    fn account_eviction(&mut self, entry: &TokenEntry) {
        self.bytes -= entry.source.len();
        self.identity_bytes -= entry.identity.len();
        self.tokens -= entry.tokens.len();
        self.evictions = self.evictions.saturating_add(1);
    }

    // Reserve before evicting anything to retain previous snapshots when
    // either index cannot admit the new entry.
    fn reserve_admission(&mut self, identity: &str) -> Option<Arc<str>> {
        self.entries.try_reserve(1).ok()?;
        if let Some((key, _)) = self.versions.get_key_value(identity) {
            let key = key.clone();
            self.versions.get_mut(identity)?.try_reserve(1).ok()?;
            return Some(key);
        }
        let mut versions = VecDeque::new();
        versions.try_reserve(1).ok()?;
        self.versions.try_reserve(1).ok()?;
        let key: Arc<str> = Arc::from(identity);
        self.versions.insert(key.clone(), versions);
        Some(key)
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
        self.versions.clear();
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
        let Some(versions) = self.versions.remove(identity) else {
            return 0;
        };
        self.entries
            .retain(|entry| entry.identity.as_ref() != identity);
        let removed = versions.len();
        for old in versions {
            self.account_eviction(&old);
        }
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
            .versions
            .get(identity)
            .and_then(|versions| versions.iter().position(|entry| entry.source == source))
        {
            self.hits = self.hits.saturating_add(1);
            return Ok(Cow::Borrowed(&self.versions[identity][hit].tokens));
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

        let Some(key) = self.reserve_admission(identity) else {
            self.bypasses = self.bypasses.saturating_add(1);
            return Ok(Cow::Owned(tokens));
        };

        // An individually admissible entry leaves this much room for older
        // snapshots. Preserve its reserved bucket if its last version retires.
        self.trim_to(
            TokenCacheLimits {
                max_entries: self.limits.max_entries - 1,
                max_source_bytes: self.limits.max_source_bytes - source.len(),
                max_identity_bytes: self.limits.max_identity_bytes - identity.len(),
                max_tokens: self.limits.max_tokens - tokens.len(),
            },
            Some(identity),
        );

        self.bytes += source.len();
        self.identity_bytes += identity.len();
        self.tokens += tokens.len();
        let entry = Arc::new(TokenEntry {
            identity: key,
            source: source.to_owned(),
            tokens,
        });
        self.versions
            .get_mut(identity)
            .expect("reserved version bucket")
            .push_back(entry.clone());
        self.entries.push_back(entry);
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

    #[derive(Default)]
    struct FifoModel {
        entries: Vec<(String, String, usize)>,
        hits: u64,
        misses: u64,
        bypasses: u64,
        evictions: u64,
    }

    impl FifoModel {
        fn stats(&self) -> TokenCacheStats {
            TokenCacheStats {
                entries: self.entries.len(),
                retained_source_bytes: self.entries.iter().map(|entry| entry.1.len()).sum(),
                retained_identity_bytes: self.entries.iter().map(|entry| entry.0.len()).sum(),
                retained_tokens: self.entries.iter().map(|entry| entry.2).sum(),
                hits: self.hits,
                misses: self.misses,
                bypasses: self.bypasses,
                evictions: self.evictions,
            }
        }

        fn trim(&mut self, limits: TokenCacheLimits) {
            loop {
                let stats = self.stats();
                if stats.entries <= limits.max_entries
                    && stats.retained_source_bytes <= limits.max_source_bytes
                    && stats.retained_identity_bytes <= limits.max_identity_bytes
                    && stats.retained_tokens <= limits.max_tokens
                {
                    break;
                }
                self.entries.remove(0);
                self.evictions += 1;
            }
        }

        fn request(
            &mut self,
            identity: &str,
            source: &str,
            limits: TokenCacheLimits,
        ) -> Result<(bool, Vec<Token>), Diagnostic> {
            // This oracle recomputes tokens rather than copying cache-owned
            // storage. Its plain linear sequence owns the only eviction order.
            let expected = lexer::lex(source)?;
            if self
                .entries
                .iter()
                .any(|entry| entry.0 == identity && entry.1 == source)
            {
                self.hits += 1;
                return Ok((true, expected));
            }
            self.misses += 1;
            let count = expected.len();
            let fits = limits.max_entries > 0
                && source.len() <= limits.max_source_bytes
                && identity.len() <= limits.max_identity_bytes
                && count <= limits.max_tokens;
            if fits {
                self.entries
                    .push((identity.to_owned(), source.to_owned(), count));
                self.trim(limits);
            } else {
                self.bypasses += 1;
            }
            Ok((fits, expected))
        }
    }

    #[test]
    fn mixed_versions_purges_tightening_and_lex_errors_match_fifo_model() {
        let mut active = TokenCacheLimits::default();
        let mut cache = TokenCache::new(active);
        let mut model = FifoModel::default();
        let names = ["a.srp", "b.srp", "nested/a.srp", "x", ""];
        let texts = ["", "print(1);", "print(2);", "// 😀", "bind λ", r#""""#];
        let mut state: u64 = 0x746f_6b65_6e73;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as usize
        };
        for step in 0..8192 {
            let identity = names[next() % names.len()];
            match next() % 23 {
                0 => {
                    active = TokenCacheLimits {
                        max_entries: next() % 13,
                        max_source_bytes: next() % 70,
                        max_identity_bytes: next() % 95,
                        max_tokens: next() % 70,
                    };
                    cache.set_limits(active);
                    model.trim(active);
                }
                1..=3 => {
                    let old = model.entries.len();
                    model.entries.retain(|entry| entry.0 != identity);
                    model.evictions += (old - model.entries.len()) as u64;
                    assert_eq!(cache.evict_identity(identity), old - model.entries.len());
                }
                4 => {
                    cache.clear();
                    model.evictions += model.entries.len() as u64;
                    model.entries.clear();
                }
                _ => {
                    let source = texts[next() % texts.len()];
                    let expected = model.request(identity, source, active);
                    match (cache.lex(identity, source), expected) {
                        (Ok(found), Ok((borrowed, expected))) => {
                            assert_eq!(matches!(found, Cow::Borrowed(_)), borrowed);
                            assert_eq!(found.as_ref(), expected);
                        }
                        (Err(found), Err(expected)) => {
                            assert_eq!(found.span, expected.span);
                            assert_eq!(found.kind, expected.kind);
                        }
                        (actual, expected) => panic!("{step}: {actual:?} vs {expected:?}"),
                    }
                }
            }
            assert_eq!(cache.stats(), model.stats(), "step {step}");
            assert!(cache.versions.values().all(|versions| !versions.is_empty()));
        }
    }

    #[test]
    fn replacing_the_only_version_does_not_lose_its_reserved_bucket() {
        let mut cache = TokenCache::new(TokenCacheLimits {
            max_entries: 1,
            ..TokenCacheLimits::default()
        });
        cache.lex("entry.srp", "1").unwrap();
        cache.lex("entry.srp", "2").unwrap();
        assert_eq!(cache.stats().evictions, 1);
        let address = cache.lex("entry.srp", "2").unwrap().as_ptr();
        assert_eq!(cache.lex("entry.srp", "2").unwrap().as_ptr(), address);
        assert_eq!(cache.stats().hits, 2);
        assert_eq!(cache.evict_identity("entry.srp"), 1);
        assert!(cache.versions.is_empty());
        cache.lex("entry.srp", "1").unwrap();
        assert_eq!(cache.stats().misses, 3);
    }
}
