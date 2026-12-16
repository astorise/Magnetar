
use super::*;

fn dev(name: &str) -> DeviceId {
    DeviceId::new(name)
}

fn demand(name: &str, bytes: u64) -> PrefillDeviceDemand {
    PrefillDeviceDemand {
        device: dev(name),
        lower_bound_bytes: bytes,
    }
}

#[test]
fn disabled_admission_queries_nothing_and_refuses_nothing() {
    let asked = std::cell::Cell::new(false);
    let result = admit_prefill(
        false,
        |_| {
            asked.set(true);
            Some(0)
        },
        &[demand("gpu0", 1 << 40)],
    );
    assert!(result.is_ok());
    assert!(!asked.get(), "a disabled check must not query the Device");
}

#[test]
fn unknown_free_memory_is_never_a_refusal() {
    let result = admit_prefill(true, |_| None, &[demand("gpu0", u64::MAX)]);
    assert!(result.is_ok());
}

#[test]
fn a_bound_within_the_budget_is_admitted() {
    // free 1000, budget 900: a bound of 900 is exactly on the line.
    let result = admit_prefill(true, |_| Some(1000), &[demand("gpu0", 900)]);
    assert!(result.is_ok());
}

#[test]
fn a_bound_above_the_budget_is_refused_with_the_shortfall_named() {
    let refusal = admit_prefill(true, |_| Some(1000), &[demand("gpu0", 901)]).unwrap_err();
    assert_eq!(refusal.device, dev("gpu0"));
    assert_eq!(refusal.budget_bytes(), 900);
    assert_eq!(refusal.shortfall_bytes(), 1);
    let text = refusal.to_string();
    assert!(text.contains("before its first layer"), "{text}");
    assert!(text.contains("shortfall 1 bytes"), "{text}");
}

#[test]
fn a_bound_that_exceeds_free_memory_is_refused_even_when_free_is_tiny() {
    // The lower bound alone is above what the Device has: the strictest
    // case of the rule, reached without any estimate of attention.
    let refusal = admit_prefill(true, |_| Some(176 << 20), &[demand("gpu1", 1 << 30)]);
    assert!(refusal.is_err());
}

#[test]
fn only_the_device_that_cannot_hold_its_demand_is_named() {
    let answers = |device: &DeviceId| match device.as_str() {
        "gpu0" => Some(10_000),
        "gpu1" => Some(100),
        _ => None,
    };
    let refusal = admit_prefill(
        true,
        answers,
        &[
            demand("gpu0", 1_000),
            demand("gpu1", 1_000),
            demand("gpu2", u64::MAX),
        ],
    )
    .unwrap_err();
    assert_eq!(refusal.device, dev("gpu1"));
}

#[test]
fn residual_stream_bound_scales_with_rows_and_saturates() {
    assert_eq!(residual_stream_lower_bound(16_384, 2048), 16_384 * 2048 * 4);
    assert_eq!(residual_stream_lower_bound(u64::MAX, 2), u64::MAX);
}

#[test]
fn budget_comparison_is_exact_for_large_values() {
    let free = u64::MAX;
    let budget = budget_of(free);
    assert!(admit_prefill(true, |_| Some(free), &[demand("gpu0", budget)]).is_ok());
    assert!(admit_prefill(true, |_| Some(free), &[demand("gpu0", budget + 1)]).is_err());
}
