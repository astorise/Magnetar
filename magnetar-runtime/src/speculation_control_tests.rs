//! Deterministic unit tests for `speculation_control`. No model is run.

use crate::GenerationParameters;
use crate::speculation_control::{
    AcceptanceWindow, DraftLengthLadder, FallbackReason, SpeculationControlError,
    SpeculationController, SpeculationPhase,
};
use crate::speculative_generation::{MAX_SPECULATIVE_DRAFT_TOKENS, SpeculationSettings};

fn greedy() -> GenerationParameters {
    GenerationParameters {
        greedy: true,
        sampling_enabled: false,
        ..GenerationParameters::default()
    }
}

fn enabled(max_draft_tokens: usize) -> SpeculationSettings {
    SpeculationSettings {
        enabled: true,
        max_draft_tokens,
        ..SpeculationSettings::default()
    }
}

#[test]
fn window_rate_is_none_before_any_draft_and_exact_after() {
    let mut window = AcceptanceWindow::new(4).unwrap();
    assert!(window.is_empty());
    assert_eq!(window.acceptance_rate(), None);
    window.record(4, 1).unwrap();
    window.record(2, 2).unwrap();
    assert_eq!(window.len(), 2);
    assert_eq!(window.acceptance_rate(), Some(0.5));
}

#[test]
fn window_evicts_the_oldest_step_when_full() {
    let mut window = AcceptanceWindow::new(2).unwrap();
    window.record(4, 0).unwrap();
    window.record(4, 4).unwrap();
    assert!(window.is_full());
    window.record(4, 4).unwrap();
    assert_eq!(window.len(), 2);
    // The all-rejected step has left the window: 8 of 8 accepted.
    assert_eq!(window.acceptance_rate(), Some(1.0));
}

#[test]
fn window_refuses_zero_capacity_and_impossible_steps() {
    assert!(matches!(
        AcceptanceWindow::new(0),
        Err(SpeculationControlError::InvalidConfiguration { .. })
    ));
    let mut window = AcceptanceWindow::new(3).unwrap();
    assert_eq!(
        window.record(2, 3),
        Err(SpeculationControlError::InconsistentStep {
            drafted: 2,
            accepted: 3
        })
    );
    assert!(window.is_empty(), "a refused step is not recorded");
}

#[test]
fn default_ladder_is_one_two_four_plus_the_bound_and_starts_at_the_top() {
    let ladder = DraftLengthLadder::default_for(4).unwrap();
    assert_eq!(ladder.rungs(), &[1, 2, 4]);
    assert_eq!(ladder.current(), 4);

    let ladder = DraftLengthLadder::default_for(3).unwrap();
    assert_eq!(ladder.rungs(), &[1, 2, 3]);
    assert_eq!(ladder.current(), 3);

    let ladder = DraftLengthLadder::default_for(7).unwrap();
    assert_eq!(ladder.rungs(), &[1, 2, 4, 7]);
}

#[test]
fn ladder_refuses_a_bound_outside_the_speculative_limit() {
    assert!(DraftLengthLadder::default_for(0).is_err());
    assert!(DraftLengthLadder::default_for(MAX_SPECULATIVE_DRAFT_TOKENS + 1).is_err());
}

#[test]
fn ladder_moves_up_on_full_acceptance_and_down_below_half() {
    let mut ladder = DraftLengthLadder::default_for(7).unwrap();
    // Start at 7, the top rung: full acceptance cannot go higher.
    assert_eq!(ladder.observe(7, 7), 7);
    // Below half accepted: one rung down, then saturate at 1.
    assert_eq!(ladder.observe(7, 3), 4);
    assert_eq!(ladder.observe(4, 1), 2);
    assert_eq!(ladder.observe(2, 0), 1);
    assert_eq!(ladder.observe(1, 0), 1);
    // Full acceptance from the bottom climbs one rung.
    assert_eq!(ladder.observe(1, 1), 2);
}

#[test]
fn ladder_keeps_its_length_at_exactly_half_and_ignores_empty_drafts() {
    let mut ladder = DraftLengthLadder::default_for(4).unwrap();
    assert_eq!(
        ladder.observe(4, 2),
        4,
        "accepted * 2 == drafted keeps the length"
    );
    ladder.observe(4, 0);
    assert_eq!(ladder.current(), 2);
    assert_eq!(
        ladder.observe(0, 0),
        2,
        "a step with no drafts carries no signal"
    );
}

#[test]
fn ladder_never_leaves_its_rungs_within_the_bound() {
    // A deterministic walk over every bound, mixing outcomes.
    for bound in 1..=MAX_SPECULATIVE_DRAFT_TOKENS {
        let mut ladder = DraftLengthLadder::default_for(bound).unwrap();
        for step in 0..200usize {
            let drafted = 1 + (step * 7) % bound;
            let accepted = (step * 13) % (drafted + 1);
            let length = ladder.observe(drafted, accepted);
            assert!(
                length >= 1 && length <= bound,
                "bound {bound}, length {length}"
            );
            assert!(ladder.rungs().contains(&length));
        }
    }
}

#[test]
fn controller_speculates_with_the_bound_until_the_window_is_full() {
    let mut controller = SpeculationController::new(4, 0.5, 3).unwrap();
    assert_eq!(controller.phase(), SpeculationPhase::Speculating);
    assert_eq!(controller.draft_length(), 4);
    // Two all-rejected steps: the window is not yet full, so no fallback.
    assert_eq!(
        controller.observe_step(4, 0).unwrap(),
        SpeculationPhase::Speculating
    );
    assert_eq!(
        controller.observe_step(4, 0).unwrap(),
        SpeculationPhase::Speculating
    );
    // The third step fills the window at rate 0 < 0.5: target-only from here.
    assert_eq!(
        controller.observe_step(4, 0).unwrap(),
        SpeculationPhase::TargetOnly(FallbackReason::LowAcceptance)
    );
    assert_eq!(controller.draft_length(), 0);
}

#[test]
fn controller_does_not_fall_back_when_rate_equals_the_minimum() {
    let mut controller = SpeculationController::new(4, 0.5, 2).unwrap();
    controller.observe_step(4, 2).unwrap();
    assert_eq!(
        controller.observe_step(4, 2).unwrap(),
        SpeculationPhase::Speculating
    );
    assert_eq!(controller.window().acceptance_rate(), Some(0.5));
}

#[test]
fn controller_fallback_is_terminal_for_the_request() {
    let mut controller = SpeculationController::new(2, 0.5, 1).unwrap();
    controller.observe_step(2, 0).unwrap();
    assert!(matches!(
        controller.phase(),
        SpeculationPhase::TargetOnly(_)
    ));
    // Later accepted drafts (for example from a target-only step) do not re-enable it.
    assert_eq!(
        controller.observe_step(2, 2).unwrap(),
        SpeculationPhase::TargetOnly(FallbackReason::LowAcceptance)
    );
    assert_eq!(
        controller.window().len(),
        1,
        "no step is recorded once target-only"
    );
}

#[test]
fn empty_drafts_do_not_count_toward_the_window() {
    let mut controller = SpeculationController::new(4, 0.5, 2).unwrap();
    controller.observe_step(0, 0).unwrap();
    controller.observe_step(0, 0).unwrap();
    assert!(controller.window().is_empty());
    assert_eq!(controller.phase(), SpeculationPhase::Speculating);
}

#[test]
fn controller_refuses_inconsistent_steps_and_bad_thresholds() {
    let mut controller = SpeculationController::new(4, 0.5, 2).unwrap();
    assert!(controller.observe_step(2, 3).is_err());
    assert!(SpeculationController::new(4, f32::NAN, 2).is_err());
    assert!(SpeculationController::new(4, 1.5, 2).is_err());
}

#[test]
fn request_under_disabled_settings_starts_target_only() {
    let settings = SpeculationSettings::default();
    let controller = SpeculationController::for_request(&settings, &greedy()).unwrap();
    assert_eq!(
        controller.phase(),
        SpeculationPhase::TargetOnly(FallbackReason::NotSpeculating)
    );
    assert_eq!(controller.draft_length(), 0);
}

#[test]
fn stochastic_request_starts_target_only_even_when_enabled() {
    let parameters = GenerationParameters {
        greedy: false,
        sampling_enabled: true,
        ..GenerationParameters::default()
    };
    let controller = SpeculationController::for_request(&enabled(4), &parameters).unwrap();
    assert_eq!(
        controller.phase(),
        SpeculationPhase::TargetOnly(FallbackReason::NotSpeculating)
    );
}

#[test]
fn greedy_request_with_enabled_settings_speculates_at_the_bound() {
    let controller = SpeculationController::for_request(&enabled(3), &greedy()).unwrap();
    assert_eq!(controller.phase(), SpeculationPhase::Speculating);
    assert_eq!(controller.draft_length(), 3);
    assert_eq!(controller.window().len(), 0);
}

#[test]
fn invalid_enabled_settings_are_refused_before_any_controller_exists() {
    let settings = SpeculationSettings {
        enabled: true,
        max_draft_tokens: 0,
        ..SpeculationSettings::default()
    };
    assert!(matches!(
        SpeculationController::for_request(&settings, &greedy()),
        Err(SpeculationControlError::Settings(_))
    ));
}

#[test]
fn disabled_settings_with_unused_values_still_build_a_target_only_controller() {
    let settings = SpeculationSettings {
        enabled: false,
        max_draft_tokens: 0,
        min_acceptance_rate: 7.0,
        ..SpeculationSettings::default()
    };
    assert!(settings.validate().is_ok());
    let controller = SpeculationController::for_request(&settings, &greedy()).unwrap();
    assert_eq!(
        controller.phase(),
        SpeculationPhase::TargetOnly(FallbackReason::NotSpeculating)
    );
    assert_eq!(controller.draft_length(), 0);
}
