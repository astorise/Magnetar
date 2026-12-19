//! Qualified optimized attention profiles and their planning
//! (`qualify-fusion-and-optimized-attention`, B07).
//!
//! [`plan_attention`] is a pure function. It chooses between a declared
//! optimized attention profile (FlashAttention-style or SDPA) and the
//! reference attention path. It records a named reason for every optimized
//! candidate it rejects, so a caller can see why the reference path was
//! selected.
//!
//! The declared limits are not evidence of support. No Provider advertises
//! these profiles, and no graph or dispatch path calls [`plan_attention`]
//! yet. A profile is qualified only after its kernels pass conformance and
//! the real-checkpoint campaigns recorded in `tasks.md`.
//!
//! Selection rules:
//!
//! 1. A candidate is rejected with the first reason that applies, checked in
//!    this order: phase, dtype, mask, empty shape, query length, head arrangement, group
//!    size, head dimension, empty context, context length, workspace
//!    overflow, workspace over headroom.
//! 2. Among accepted candidates the smallest declared workspace wins. Equal
//!    workspaces are broken by the smaller profile id, so the choice does not
//!    depend on the order of `available`.
//! 3. When no candidate is accepted, the reference path is selected. It is
//!    always available and is never rejected.
//!
//! Every shape is handled without panicking: zero heads, `kv_heads >
//! query_heads`, zero context and overflowing workspace sizes are all named
//! rejections.

/// The mask a request applies to its attention scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionMask {
    /// No mask: every key is visible to every query.
    None,
    /// Each query sees only keys at or before its position.
    Causal,
    /// Keys past each sequence's end are masked out.
    Padding,
    /// A sliding window over the keys. No declared profile supports it.
    SlidingWindow,
}

/// The phase a request runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionPhase {
    /// Many query rows against the keys of the prompt.
    Prefill,
    /// One query row per step against the cached keys.
    IncrementalDecode,
}

/// The element type of queries, keys, values and outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionDType {
    Float32,
    Float16,
    BFloat16,
}

/// One attention call. `context_len` is the number of keys each query may
/// read, which for prefill is at least `query_len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionRequest {
    pub phase: AttentionPhase,
    pub dtype: AttentionDType,
    pub mask: AttentionMask,
    pub batch: u64,
    pub query_heads: u64,
    pub kv_heads: u64,
    pub query_len: u64,
    pub context_len: u64,
    pub head_dim: u64,
}

/// Bytes of workspace a profile needs for `(batch, heads, context, head_dim)`,
/// where `heads` is the query head count. `None` means the size overflows
/// `u64`.
pub type WorkspaceFormula = fn(batch: u64, heads: u64, context: u64, head_dim: u64) -> Option<u64>;

/// A qualified attention profile and its explicit support limits.
#[derive(Clone, Debug)]
pub struct AttentionProfile {
    /// Stable identifier, also the tie-break key of the selection.
    pub id: &'static str,
    pub masks: &'static [AttentionMask],
    pub phases: &'static [AttentionPhase],
    pub dtypes: &'static [AttentionDType],
    /// Head dimensions the profile's kernels were built for.
    pub head_dims: &'static [u64],
    /// The longest context, in keys, the profile supports.
    pub max_context: u64,
    /// The largest GQA group: query heads per KV head.
    pub max_group_size: u64,
    /// The most query rows one call can carry: one for a single-row decode
    /// profile, `u64::MAX` for a profile with no such limit.
    pub max_query_len: u64,
    pub workspace: WorkspaceFormula,
}

/// Why an optimized candidate was not selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectionReason {
    /// The profile does not run in this phase.
    Phase(AttentionPhase),
    /// The profile does not support this dtype.
    Dtype(AttentionDType),
    /// The profile does not support this mask.
    UnsupportedMask(AttentionMask),
    /// The batch or the query length is zero.
    EmptyShape,
    /// The request carries more query rows than the profile supports.
    QueryLenUnsupported { query_len: u64, max_query_len: u64 },
    /// The query or KV head count is zero.
    ZeroHeads,
    /// There are more KV heads than query heads.
    KvHeadsExceedQueryHeads { query_heads: u64, kv_heads: u64 },
    /// The query heads are not a multiple of the KV heads.
    GroupingNotIntegral { query_heads: u64, kv_heads: u64 },
    /// The GQA group (query heads per KV head) is larger than the profile allows.
    GroupSizeUnsupported {
        group_size: u64,
        max_group_size: u64,
    },
    /// The profile was not built for this head dimension.
    HeadDimUnsupported(u64),
    /// The context holds no keys.
    EmptyContext,
    /// The context is longer than the profile supports.
    ContextTooLong { context_len: u64, max_context: u64 },
    /// The workspace size overflows `u64`.
    WorkspaceOverflow,
    /// The workspace needs more bytes than the memory headroom.
    WorkspaceOverHeadroom {
        required_bytes: u64,
        headroom_bytes: u64,
    },
}

/// A rejected optimized candidate and its reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidateRejection {
    pub profile: &'static str,
    pub reason: RejectionReason,
}

/// The attention path a plan selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionChoice {
    /// The optimized profile with this id.
    Optimized(&'static str),
    /// The reference attention path, always available.
    Reference,
}

/// The result of [`plan_attention`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionPlan {
    pub choice: AttentionChoice,
    /// Workspace the chosen path needs. The reference path reports zero.
    pub workspace_bytes: u64,
    /// One entry per rejected optimized candidate, in `available` order.
    pub rejections: Vec<CandidateRejection>,
}

/// Workspace of a tiled profile: a running max, a running sum and an output
/// accumulator per (batch, head, dimension) row, all `f32`. It does not grow
/// with the context, which is what tiling is for.
fn tiled_workspace(batch: u64, heads: u64, _context: u64, head_dim: u64) -> Option<u64> {
    batch
        .checked_mul(heads)?
        .checked_mul(head_dim.checked_add(2)?)?
        .checked_mul(4)
}

/// Workspace of a materialized SDPA profile: one `f32` score per key, for
/// each (batch, head). It grows with the context.
fn materialized_workspace(batch: u64, heads: u64, context: u64, _head_dim: u64) -> Option<u64> {
    batch
        .checked_mul(heads)?
        .checked_mul(context)?
        .checked_mul(4)
}

/// Tiled FlashAttention-style profile: prefill and decode, causal or
/// unmasked, `f32`, head dimensions 64 and 128, contexts up to 4096 keys,
/// GQA groups up to 8 query heads per KV head.
pub const FLASH_TILED_F32: AttentionProfile = AttentionProfile {
    id: "flash-tiled-f32",
    masks: &[
        AttentionMask::None,
        AttentionMask::Causal,
        AttentionMask::Padding,
    ],
    phases: &[AttentionPhase::Prefill, AttentionPhase::IncrementalDecode],
    dtypes: &[AttentionDType::Float32],
    head_dims: &[64, 128],
    max_context: 4096,
    max_group_size: 8,
    max_query_len: u64::MAX,
    workspace: tiled_workspace,
};

/// Materialized SDPA profile for incremental decode only: one query row per
/// step, causal or unmasked, `f32`, the same head dimensions, contexts up to
/// 4096 keys and GQA groups up to 8.
pub const SDPA_DECODE_F32: AttentionProfile = AttentionProfile {
    id: "sdpa-decode-f32",
    masks: &[AttentionMask::None, AttentionMask::Causal],
    phases: &[AttentionPhase::IncrementalDecode],
    dtypes: &[AttentionDType::Float32],
    head_dims: &[64, 128],
    max_context: 4096,
    max_group_size: 8,
    max_query_len: 1,
    workspace: materialized_workspace,
};

/// The declared optimized profiles, in declaration order.
pub fn declared_profiles() -> Vec<AttentionProfile> {
    vec![FLASH_TILED_F32, SDPA_DECODE_F32]
}

/// The GQA group size of a head arrangement, or the reason it is invalid.
fn head_group(query_heads: u64, kv_heads: u64) -> Result<u64, RejectionReason> {
    if query_heads == 0 || kv_heads == 0 {
        return Err(RejectionReason::ZeroHeads);
    }
    if kv_heads > query_heads {
        return Err(RejectionReason::KvHeadsExceedQueryHeads {
            query_heads,
            kv_heads,
        });
    }
    if !query_heads.is_multiple_of(kv_heads) {
        return Err(RejectionReason::GroupingNotIntegral {
            query_heads,
            kv_heads,
        });
    }
    Ok(query_heads / kv_heads)
}

/// The workspace a profile needs for `request`, or the first reason it cannot
/// serve the request.
fn check_candidate(
    request: &AttentionRequest,
    profile: &AttentionProfile,
    memory_headroom: u64,
) -> Result<u64, RejectionReason> {
    if !profile.phases.contains(&request.phase) {
        return Err(RejectionReason::Phase(request.phase));
    }
    if !profile.dtypes.contains(&request.dtype) {
        return Err(RejectionReason::Dtype(request.dtype));
    }
    if !profile.masks.contains(&request.mask) {
        return Err(RejectionReason::UnsupportedMask(request.mask));
    }
    if request.batch == 0 || request.query_len == 0 {
        return Err(RejectionReason::EmptyShape);
    }
    if request.query_len > profile.max_query_len {
        return Err(RejectionReason::QueryLenUnsupported {
            query_len: request.query_len,
            max_query_len: profile.max_query_len,
        });
    }
    let group_size = head_group(request.query_heads, request.kv_heads)?;
    if group_size > profile.max_group_size {
        return Err(RejectionReason::GroupSizeUnsupported {
            group_size,
            max_group_size: profile.max_group_size,
        });
    }
    if !profile.head_dims.contains(&request.head_dim) {
        return Err(RejectionReason::HeadDimUnsupported(request.head_dim));
    }
    if request.context_len == 0 {
        return Err(RejectionReason::EmptyContext);
    }
    if request.context_len > profile.max_context {
        return Err(RejectionReason::ContextTooLong {
            context_len: request.context_len,
            max_context: profile.max_context,
        });
    }
    let required_bytes = (profile.workspace)(
        request.batch,
        request.query_heads,
        request.context_len,
        request.head_dim,
    )
    .ok_or(RejectionReason::WorkspaceOverflow)?;
    if required_bytes > memory_headroom {
        return Err(RejectionReason::WorkspaceOverHeadroom {
            required_bytes,
            headroom_bytes: memory_headroom,
        });
    }
    Ok(required_bytes)
}

/// Plans one attention call: selects the qualified optimized profile with
/// the smallest workspace (ties broken by id), or the reference path when no
/// candidate qualifies. Every rejected candidate is recorded with its reason.
/// The reference path is always available, so this never fails.
pub fn plan_attention(
    request: &AttentionRequest,
    available_profiles: &[AttentionProfile],
    memory_headroom: u64,
) -> AttentionPlan {
    let mut accepted: Vec<(u64, &AttentionProfile)> = Vec::new();
    let mut rejections = Vec::new();
    for profile in available_profiles {
        match check_candidate(request, profile, memory_headroom) {
            Ok(workspace_bytes) => accepted.push((workspace_bytes, profile)),
            Err(reason) => rejections.push(CandidateRejection {
                profile: profile.id,
                reason,
            }),
        }
    }
    accepted.sort_by(|(left_bytes, left), (right_bytes, right)| {
        left_bytes
            .cmp(right_bytes)
            .then_with(|| left.id.cmp(right.id))
    });
    match accepted.first() {
        Some((workspace_bytes, profile)) => AttentionPlan {
            choice: AttentionChoice::Optimized(profile.id),
            workspace_bytes: *workspace_bytes,
            rejections,
        },
        None => AttentionPlan {
            choice: AttentionChoice::Reference,
            workspace_bytes: 0,
            rejections,
        },
    }
}
