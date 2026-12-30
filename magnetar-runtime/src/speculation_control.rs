//! Speculation control policy (`verify-speculative-and-mtp-generation`, task 2.4).
//!
//! Pure, deterministic logic that decides, per request, how long the next
//! draft may be and when a request stops speculating altogether:
//!
//! - [`AcceptanceWindow`] keeps the drafted and accepted counts of the last
//!   speculative steps and reports their ratio.
//! - [`DraftLengthLadder`] moves the draft length one rung at a time among a
//!   fixed set of lengths no larger than the configured bound. The rungs are
//!   the lengths a verification step would be captured for, so the length
//!   never leaves that set.
//! - [`SpeculationController`] combines the two into a fallback state machine.
//!   A request speculates until its windowed acceptance rate falls below the
//!   configured minimum; it then stays target-only for the rest of the request.
//!   Target-only is also the phase for requests that cannot speculate (disabled
//!   settings, stochastic selection).
//!
//! Nothing here runs a model. The controller is fed the drafted and accepted
//! counts of each step by its caller, and the caller decides what a target-only
//! step means for its target.

use crate::GenerationParameters;
use crate::speculative_generation::{
    ACCEPTANCE_WINDOW_STEPS, MAX_SPECULATIVE_DRAFT_TOKENS, SpeculationError, SpeculationSettings,
};
use std::collections::VecDeque;
use std::fmt;

/// Error for an invalid control configuration or an inconsistent observation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpeculationControlError {
    /// A window, bound or rung list cannot be used.
    InvalidConfiguration { message: String },
    /// A step reported more accepted than drafted tokens.
    InconsistentStep { drafted: usize, accepted: usize },
    /// The settings were refused by [`SpeculationSettings::validate`].
    Settings(SpeculationError),
}

impl fmt::Display for SpeculationControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration { message } => {
                write!(f, "speculation control configuration invalid: {message}")
            }
            Self::InconsistentStep { drafted, accepted } => write!(
                f,
                "speculation step accepted {accepted} of {drafted} drafts, which is impossible"
            ),
            Self::Settings(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for SpeculationControlError {}

/// Rolling window over the last `capacity` speculative steps.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AcceptanceWindow {
    capacity: usize,
    steps: VecDeque<(usize, usize)>,
}

impl AcceptanceWindow {
    pub fn new(capacity: usize) -> Result<Self, SpeculationControlError> {
        if capacity == 0 {
            return Err(SpeculationControlError::InvalidConfiguration {
                message: "acceptance window needs at least one step".into(),
            });
        }
        Ok(Self {
            capacity,
            steps: VecDeque::with_capacity(capacity),
        })
    }

    /// Records one speculative step. Older steps leave the window first.
    pub fn record(
        &mut self,
        drafted: usize,
        accepted: usize,
    ) -> Result<(), SpeculationControlError> {
        if accepted > drafted {
            return Err(SpeculationControlError::InconsistentStep { drafted, accepted });
        }
        if self.steps.len() == self.capacity {
            self.steps.pop_front();
        }
        self.steps.push_back((drafted, accepted));
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// True once the window holds `capacity` steps.
    pub fn is_full(&self) -> bool {
        self.steps.len() == self.capacity
    }

    /// Accepted over drafted tokens across the window, or `None` when no draft
    /// was proposed in it.
    pub fn acceptance_rate(&self) -> Option<f64> {
        let (drafted, accepted) = self
            .steps
            .iter()
            .fold((0usize, 0usize), |(d, a), (sd, sa)| (d + sd, a + sa));
        (drafted > 0).then_some(accepted as f64 / drafted as f64)
    }
}

/// Fixed, ascending set of draft lengths no larger than a bound. The current
/// length is one rung of the set and moves one rung at a time.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DraftLengthLadder {
    rungs: Vec<usize>,
    index: usize,
}

/// Rungs a request may use by default, below the bound: one, two and four.
pub const DEFAULT_DRAFT_RUNGS: [usize; 3] = [1, 2, 4];

impl DraftLengthLadder {
    /// Builds the ladder from `rungs` that fit within `bound`, always adding
    /// `bound` itself so the largest permitted length is reachable. Starts at
    /// the largest rung, as a request begins optimistic and backs off.
    pub fn new(bound: usize, rungs: &[usize]) -> Result<Self, SpeculationControlError> {
        if bound == 0 || bound > MAX_SPECULATIVE_DRAFT_TOKENS {
            return Err(SpeculationControlError::InvalidConfiguration {
                message: format!(
                    "draft length bound must be between 1 and {MAX_SPECULATIVE_DRAFT_TOKENS}"
                ),
            });
        }
        let mut kept: Vec<usize> = rungs
            .iter()
            .copied()
            .filter(|rung| (1..=bound).contains(rung))
            .chain(std::iter::once(bound))
            .collect();
        kept.sort_unstable();
        kept.dedup();
        let index = kept.len() - 1;
        Ok(Self { rungs: kept, index })
    }

    /// The default ladder for a bound: [`DEFAULT_DRAFT_RUNGS`] plus the bound.
    pub fn default_for(bound: usize) -> Result<Self, SpeculationControlError> {
        Self::new(bound, &DEFAULT_DRAFT_RUNGS)
    }

    pub fn current(&self) -> usize {
        self.rungs[self.index]
    }

    pub fn rungs(&self) -> &[usize] {
        &self.rungs
    }

    /// Moves one rung by the outcome of a step. A fully accepted draft moves up;
    /// fewer than half accepted moves down; anything between keeps the length.
    /// A step with no drafts carries no signal and changes nothing.
    pub fn observe(&mut self, drafted: usize, accepted: usize) -> usize {
        if drafted == 0 {
            return self.current();
        }
        if accepted == drafted {
            if self.index + 1 < self.rungs.len() {
                self.index += 1;
            }
        } else if accepted * 2 < drafted && self.index > 0 {
            self.index -= 1;
        }
        self.current()
    }
}

/// Why a request runs target-only for the rest of its life.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FallbackReason {
    /// Speculation is off for this request or refused for its selection.
    NotSpeculating,
    /// Windowed acceptance fell below the configured minimum.
    LowAcceptance,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpeculationPhase {
    Speculating,
    TargetOnly(FallbackReason),
}

/// Per-request fallback state machine over the acceptance window and ladder.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeculationController {
    window: AcceptanceWindow,
    ladder: DraftLengthLadder,
    min_acceptance_rate: f64,
    phase: SpeculationPhase,
}

impl SpeculationController {
    /// A controller that speculates with drafts up to `bound` tokens. The
    /// fallback is evaluated once `window_steps` speculative steps have run.
    pub fn new(
        bound: usize,
        min_acceptance_rate: f32,
        window_steps: usize,
    ) -> Result<Self, SpeculationControlError> {
        if !min_acceptance_rate.is_finite() || !(0.0..=1.0).contains(&min_acceptance_rate) {
            return Err(SpeculationControlError::InvalidConfiguration {
                message: "minimum acceptance rate must be finite and within 0..=1".into(),
            });
        }
        Ok(Self {
            window: AcceptanceWindow::new(window_steps)?,
            ladder: DraftLengthLadder::default_for(bound)?,
            min_acceptance_rate: f64::from(min_acceptance_rate),
            phase: SpeculationPhase::Speculating,
        })
    }

    /// Controller for a request under `settings`. Requests the settings do not
    /// cover (disabled, or stochastic selection) start target-only.
    pub fn for_request(
        settings: &SpeculationSettings,
        parameters: &GenerationParameters,
    ) -> Result<Self, SpeculationControlError> {
        settings
            .validate()
            .map_err(SpeculationControlError::Settings)?;
        // Disabled settings are valid with any draft bound or threshold, so
        // they build an inert controller from fixed defaults instead.
        let (bound, minimum) = if settings.enabled {
            (settings.max_draft_tokens, settings.min_acceptance_rate)
        } else {
            (1, 0.0)
        };
        let mut controller = Self::new(bound, minimum, ACCEPTANCE_WINDOW_STEPS as usize)?;
        if !settings.enabled || !settings.applies_to(parameters) {
            controller.phase = SpeculationPhase::TargetOnly(FallbackReason::NotSpeculating);
        }
        Ok(controller)
    }

    pub fn phase(&self) -> SpeculationPhase {
        self.phase
    }

    /// Draft length for the next step: zero once target-only.
    pub fn draft_length(&self) -> usize {
        match self.phase {
            SpeculationPhase::Speculating => self.ladder.current(),
            SpeculationPhase::TargetOnly(_) => 0,
        }
    }

    pub fn window(&self) -> &AcceptanceWindow {
        &self.window
    }

    pub fn ladder(&self) -> &DraftLengthLadder {
        &self.ladder
    }

    /// Feeds the outcome of one step and returns the phase for the next one.
    /// Target-only requests are not affected. A step with no drafts is not
    /// recorded in the window.
    pub fn observe_step(
        &mut self,
        drafted: usize,
        accepted: usize,
    ) -> Result<SpeculationPhase, SpeculationControlError> {
        if self.phase != SpeculationPhase::Speculating || drafted == 0 {
            return Ok(self.phase);
        }
        self.window.record(drafted, accepted)?;
        self.ladder.observe(drafted, accepted);
        if self.window.is_full()
            && self
                .window
                .acceptance_rate()
                .is_some_and(|rate| rate < self.min_acceptance_rate)
        {
            self.phase = SpeculationPhase::TargetOnly(FallbackReason::LowAcceptance);
        }
        Ok(self.phase)
    }
}
