//! A deterministic model of two prefix lookup strategies, for the Radix/Trie
//! choice of `reuse-compatible-prefixes-in-batches` task 2.1.
//!
//! The comparison counts work, not time. Two costs are counted:
//!
//! - `fingerprint_compares`: one per fingerprint equality test.
//! - `token_compares`: one per token equality test. In the scan, one per token
//!   position tested against an entry. In the trie, one per key test while a
//!   child is located among a node's children (a binary search, so about
//!   log2 of the fan-out per step).
//!
//! `ScanIndex` mirrors the current index: a flat list visited in order, with
//! one fingerprint comparison per entry (`PrefixCacheManager::lookup`). The
//! reuse path's longest-prefix search is also a flat scan
//! (`reusable_prefix_index`), so `ScanIndex::longest_prefix` mirrors it on
//! tokens alone. `TrieIndex` is the trie-shaped alternative over the same
//! entries. Both return the same answers, which the tests check on every query.
//!
//! This module is test-only. It is not a production index. The timed
//! comparison, against the production registry scan, is
//! `prefix_lookup_timing_scan_against_trie` in the reuse path's tests.

use super::PrefixCacheFingerprint;
use crate::TokenId;

/// The counted work of a set of lookups.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct LookupCost {
    pub(crate) lookups: u64,
    pub(crate) fingerprint_compares: u64,
    pub(crate) token_compares: u64,
}

impl LookupCost {
    /// Every counted comparison.
    pub(crate) fn comparisons(&self) -> u64 {
        self.fingerprint_compares + self.token_compares
    }
}

/// One registered prefix: its tokens and its compatibility fingerprint.
#[derive(Clone, Debug)]
pub(crate) struct IndexedPrefix {
    pub(crate) tokens: Vec<TokenId>,
    pub(crate) fingerprint: PrefixCacheFingerprint,
}

/// The index's entries in insertion order, scanned from the first.
pub(crate) struct ScanIndex {
    entries: Vec<IndexedPrefix>,
}

impl ScanIndex {
    pub(crate) fn new(entries: Vec<IndexedPrefix>) -> Self {
        Self { entries }
    }

    /// The first entry whose fingerprint equals `query`. One fingerprint
    /// comparison per entry visited.
    pub(crate) fn exact(
        &self,
        query: &PrefixCacheFingerprint,
        cost: &mut LookupCost,
    ) -> Option<usize> {
        cost.lookups += 1;
        for (index, entry) in self.entries.iter().enumerate() {
            cost.fingerprint_compares += 1;
            if entry.fingerprint == *query {
                return Some(index);
            }
        }
        None
    }

    /// The longest entry whose tokens are a strict prefix of `prompt`; the
    /// first such entry wins a tie. One token comparison per position tested.
    pub(crate) fn longest_prefix(
        &self,
        prompt: &[TokenId],
        cost: &mut LookupCost,
    ) -> Option<usize> {
        cost.lookups += 1;
        let mut best: Option<(usize, usize)> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            let mut matched = 0;
            while matched < entry.tokens.len() {
                cost.token_compares += 1;
                if matched >= prompt.len() || prompt[matched] != entry.tokens[matched] {
                    break;
                }
                matched += 1;
            }
            let strict = entry.tokens.len() < prompt.len();
            if matched == entry.tokens.len()
                && strict
                && best.is_none_or(|(length, _)| entry.tokens.len() > length)
            {
                best = Some((entry.tokens.len(), index));
            }
        }
        best.map(|(_, index)| index)
    }
}

#[derive(Clone, Debug, Default)]
struct Node {
    /// Child edges, sorted by token.
    children: Vec<(TokenId, usize)>,
    /// Entries whose tokens end at this node, in insertion order.
    entries: Vec<usize>,
}

/// A token trie over the entries. Each entry sits at the node its tokens end
/// at.
pub(crate) struct TrieIndex {
    entries: Vec<IndexedPrefix>,
    nodes: Vec<Node>,
}

impl TrieIndex {
    pub(crate) fn new(entries: Vec<IndexedPrefix>) -> Self {
        let mut trie = Self {
            entries: Vec::new(),
            nodes: vec![Node::default()],
        };
        for (index, entry) in entries.iter().enumerate() {
            let mut node = 0;
            for &token in &entry.tokens {
                node = trie.child_or_insert(node, token);
            }
            trie.nodes[node].entries.push(index);
        }
        trie.entries = entries;
        trie
    }

    fn child_or_insert(&mut self, node: usize, token: TokenId) -> usize {
        match self.nodes[node]
            .children
            .binary_search_by_key(&token, |&(key, _)| key)
        {
            Ok(position) => self.nodes[node].children[position].1,
            Err(position) => {
                let child = self.nodes.len();
                self.nodes.push(Node::default());
                self.nodes[node].children.insert(position, (token, child));
                child
            }
        }
    }

    /// The child of `node` along `token`, counting one token comparison per
    /// key test of a binary search over the children.
    fn child(&self, node: usize, token: TokenId, cost: &mut LookupCost) -> Option<usize> {
        let children = &self.nodes[node].children;
        let (mut low, mut high) = (0, children.len());
        while low < high {
            let middle = low + (high - low) / 2;
            cost.token_compares += 1;
            match children[middle].0.cmp(&token) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Some(children[middle].1),
            }
        }
        None
    }

    /// The first entry whose fingerprint equals `query`. The walk follows the
    /// query's tokens, then compares fingerprints at the node reached. A
    /// fingerprint covers its tokens, so an equal fingerprint is at that node.
    pub(crate) fn exact(
        &self,
        tokens: &[TokenId],
        query: &PrefixCacheFingerprint,
        cost: &mut LookupCost,
    ) -> Option<usize> {
        cost.lookups += 1;
        let mut node = 0;
        for &token in tokens {
            node = self.child(node, token, cost)?;
        }
        for &index in &self.nodes[node].entries {
            cost.fingerprint_compares += 1;
            if self.entries[index].fingerprint == *query {
                return Some(index);
            }
        }
        None
    }

    /// The longest entry whose tokens are a strict prefix of `prompt`; the
    /// first such entry wins a tie. The walk stops at the first missing child.
    pub(crate) fn longest_prefix(
        &self,
        prompt: &[TokenId],
        cost: &mut LookupCost,
    ) -> Option<usize> {
        cost.lookups += 1;
        let mut best = None;
        let mut node = 0;
        for &token in prompt {
            if let Some(&first) = self.nodes[node].entries.first() {
                best = Some(first);
            }
            match self.child(node, token, cost) {
                Some(child) => node = child,
                None => return best,
            }
        }
        best
    }
}
