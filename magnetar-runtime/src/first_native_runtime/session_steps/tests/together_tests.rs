//! Unit tests: one decode step of several sessions in one pass.

use super::super::together::NotShared;
use super::*;

/// Three layers whose two query heads share one KV head.
pub(super) fn deep_model() -> ProductionLoadedModel {
    let architecture = first_native_architecture_metadata(64, 3, 2, 1, 32, 64, 258, 64);
    let mut config = FirstNativeModelConfig::new(architecture, FirstNativeRopeConfig::standard(32));
    config.hidden_activation = Some("silu".into());
    loaded_model_over(production_shaped_fixture(config))
}

/// Sessions of `prompts`, each prefilled and holding its first token.
fn prefilled(
    model: &mut ProductionLoadedModel,
    prompts: &[&str],
    max_new: usize,
) -> Vec<FirstNativeStepSession> {
    prompts
        .iter()
        .map(|prompt| {
            let mut session = model
                .begin_step_session(PromptInput::PlainText((*prompt).into()), max_new)
                .expect("session begins");
            let logits = model.step_prefill(&mut session).expect("prefill");
            let token = greedy_token_from_logits(&logits).expect("a token");
            model.step_commit(&mut session, token).expect("commit");
            session
        })
        .collect()
}

fn together(
    model: &mut ProductionLoadedModel,
    sessions: &mut [FirstNativeStepSession],
) -> Result<Vec<Vec<f32>>, NotShared> {
    let mut steps: Vec<_> = sessions.iter_mut().collect();
    model.step_decode_together(&mut steps)?;
    Ok(sessions
        .iter()
        .map(|session| session.pending.as_ref().expect("a step").logits.clone())
        .collect())
}

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|value| value.to_bits()).collect()
}

const PROMPTS: [&str; 3] = ["abcdefgh", "hi", "hey you"];

/// Sessions at different positions, each over its own rows, get from one pass
/// the very logits they get alone, step after step.
#[test]
fn a_shared_pass_gives_each_session_its_own_logits() {
    for model in [loaded_model(), deep_model()] {
        assert_shared_like_alone(model);
    }
}

fn assert_shared_like_alone(mut model: ProductionLoadedModel) {
    let mut alone = prefilled(&mut model, &PROMPTS, 5);
    let mut shared = prefilled(&mut model, &PROMPTS, 5);
    let positions: BTreeSet<u64> = shared.iter().map(|s| s.committed_rows()).collect();
    assert_eq!(positions.len(), PROMPTS.len(), "each at its own position");
    for step in 0..4 {
        let expected: Vec<Vec<f32>> = alone
            .iter_mut()
            .map(|session| model.step_decode(session).expect("a lone step"))
            .collect();
        let rows = together(&mut model, &mut shared).expect("a shared pass");
        for (index, (row, expected)) in rows.iter().zip(&expected).enumerate() {
            assert_eq!(bits(row), bits(expected), "step {step}, session {index}");
        }
        assert_ne!(rows[0], rows[1], "the sessions are different");
        for (session, row) in alone
            .iter_mut()
            .chain(&mut shared)
            .zip(expected.iter().chain(&rows))
        {
            let token = greedy_token_from_logits(row).expect("a token");
            model.step_commit(session, token).expect("commit");
        }
    }
    for session in alone.iter_mut().chain(&mut shared) {
        model.step_finish(session).expect("finish");
    }
}

/// A session leaves and another joins between two passes, and a session may
/// run a step alone in between: the rows it wrote are the same.
#[test]
fn shared_and_lone_steps_follow_each_other() {
    let mut model = loaded_model();
    let expected: Vec<Vec<TokenId>> = PROMPTS
        .iter()
        .map(|prompt| step_tokens(&mut model, prompt, 6))
        .collect();
    let mut sessions = prefilled(&mut model, &PROMPTS[..2], 6);
    let commit = |model: &mut ProductionLoadedModel,
                  sessions: &mut [FirstNativeStepSession],
                  rows: Vec<Vec<f32>>| {
        for (session, row) in sessions.iter_mut().zip(rows) {
            let token = greedy_token_from_logits(&row).expect("a token");
            model.step_commit(session, token).expect("commit");
        }
    };
    let rows = together(&mut model, &mut sessions).expect("two sessions");
    commit(&mut model, &mut sessions, rows);
    sessions.extend(prefilled(&mut model, &PROMPTS[2..], 6));
    let rows = together(&mut model, &mut sessions).expect("three sessions");
    commit(&mut model, &mut sessions, rows);
    let row = model.step_decode(&mut sessions[1]).expect("a lone step");
    commit(&mut model, &mut sessions[1..2], vec![row]);
    let mut left = sessions.remove(0);
    model.step_cancel(&mut left).expect("cancel");
    let rows = together(&mut model, &mut sessions).expect("the two that stay");
    commit(&mut model, &mut sessions, rows);
    assert_eq!(left.phase(), FirstNativeStepPhase::Closed);
    for (session, expected) in sessions.iter_mut().zip(&expected[1..]) {
        let tokens = session.committed_tokens().to_vec();
        assert_eq!(tokens, expected[..tokens.len()]);
        assert!(tokens.len() >= 3);
        model.step_finish(session).expect("finish");
    }
}

/// A pass that fails after it wrote the rows of a layer leaves every session
/// where it was: its step then runs alone and gives the same logits.
#[test]
fn a_failed_pass_leaves_each_session_to_its_own_step() {
    let mut model = deep_model();
    let mut alone = prefilled(&mut model, &PROMPTS, 3);
    let expected: Vec<Vec<f32>> = alone
        .iter_mut()
        .map(|session| model.step_decode(session).expect("a lone step"))
        .collect();
    let mut sessions = prefilled(&mut model, &PROMPTS, 3);
    break_shared_graph(&mut model, PROMPTS.len() as u64);
    let live = |model: &ProductionLoadedModel| {
        let active = |state| state == MemoryAllocationState::Active;
        let memory = model.runtime.memory();
        memory
            .allocations()
            .filter(|held| active(held.state))
            .count()
    };
    let before = live(&model);
    let failed = together(&mut model, &mut sessions);
    assert!(
        matches!(&failed, Err(NotShared::Failed(_))),
        "the pass runs and fails: {failed:?}"
    );
    assert!(live(&model) <= before, "the pass released what it wrote");
    for (session, expected) in sessions.iter_mut().zip(&expected) {
        assert_eq!(session.phase(), FirstNativeStepPhase::Committed);
        let row = model.step_decode(session).expect("a lone step");
        assert_eq!(bits(&row), bits(expected));
    }
}

/// Makes the attention nearest the graph's output refuse its inputs, once the
/// layers before it have run.
pub(super) fn break_shared_graph(model: &mut ProductionLoadedModel, rows: u64) {
    use crate::first_native_runtime::dispatch::AttentionGeometry;
    let geometry = AttentionGeometry::from(&model.fixture.config.architecture);
    model
        .verify_graphs(None, 4, rows)
        .expect("the extend graph")
        .shared(|graph| {
            let mut shared = crate::first_native_runtime::shared_decode::share_decode_graph(
                graph, rows, geometry,
            )?;
            // Topological order, not the order of node ids: ids sort as text.
            let order =
                crate::execution_graph::topological_order(&shared).expect("the graph is acyclic");
            let last = order
                .iter()
                .rev()
                .find(|id| shared.nodes[*id].operator.name() == "attention-by-row")
                .cloned()
                .expect("an attention");
            let last = shared.nodes.get_mut(&last).expect("the attention node");
            last.attributes.insert(
                "head_dimension".into(),
                crate::operator::OperatorAttributeValue::Integer(3),
            );
            Ok(shared)
        })
        .expect("the graph was not shared before");
}

/// What a pass does not take on is left to each session's own step, and
/// nothing runs.
#[test]
fn sessions_that_cannot_share_a_pass_are_refused() {
    let mut model = loaded_model();
    let mut sessions = prefilled(&mut model, &PROMPTS, 3);
    let refused = |result: Result<Vec<Vec<f32>>, NotShared>, what: &str| {
        assert!(
            matches!(&result, Err(NotShared::Unsupported(_))),
            "{what}: {result:?}"
        );
    };
    refused(together(&mut model, &mut []), "no session");
    refused(together(&mut model, &mut sessions[..1]), "one session");

    let row = model.step_decode(&mut sessions[0]).expect("a lone step");
    refused(
        together(&mut model, &mut sessions),
        "a step awaits its token",
    );
    let token = greedy_token_from_logits(&row).expect("a token");
    model.step_commit(&mut sessions[0], token).expect("commit");

    sessions[1].request.parameters.adapter_set = Some(serving_adapter());
    refused(together(&mut model, &mut sessions), "two adapter sets");
    sessions[1].request.parameters.adapter_set = None;

    model.graph_cache.set_extend_graph_export(false);
    assert_eq!(model.sessions_per_pass(), None);
    refused(together(&mut model, &mut sessions), "no extend graph");
    model.graph_cache.set_extend_graph_export(true);

    assert!(together(&mut model, &mut sessions).is_ok(), "then they can");
}

/// A session of the pass with no committed token has no row to decode: the
/// pass refuses it, rather than padding its row with another session's token.
#[test]
fn a_session_without_a_committed_token_refuses_the_pass() {
    let mut model = loaded_model();
    let mut sessions = prefilled(&mut model, &PROMPTS, 3);
    sessions[1].committed.clear();
    let failed = together(&mut model, &mut sessions);
    assert!(
        matches!(
            &failed,
            Err(NotShared::Failed(
                InferenceApiError::GenerationFailed { .. }
            ))
        ),
        "{failed:?}"
    );
}

/// Histories in another precision than f32 are not written by the pass.
#[test]
fn histories_in_another_precision_decode_alone() {
    let mut model = kv_precision_model(KvStorePrecision::Bf16, false);
    let mut sessions = prefilled(&mut model, &PROMPTS[..2], 3);
    assert!(matches!(
        together(&mut model, &mut sessions),
        Err(NotShared::Unsupported(_))
    ));
    for session in &mut sessions {
        model.step_decode(session).expect("a lone step");
    }
}

/// Sessions of two adapter sets decode in one pass per set, and a set of one
/// session decodes alone.
#[test]
fn each_adapter_set_gets_its_own_pass() {
    let mut model = deep_model();
    let adapter = register(&mut model, 'a');
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let expected = [None, Some(&adapter)].map(|set| {
        let mut session = model
            .begin_step_session_under(PromptInput::TokenIds(prompt.clone()), 2, None, set)
            .expect("session begins");
        let logits = model.step_prefill(&mut session).expect("prefill");
        decode_greedily(&mut model, &mut session, logits, 2)
    });
    let specs = [None, Some(()), None, Some(()), None].map(|adapted| {
        let mut spec = spec_for(0, &prompt, 4, None);
        if adapted.is_some() {
            spec.parameters = spec.parameters.with_adapter_set(adapter.clone());
        }
        spec
    });
    let expected = specs
        .each_ref()
        .map(|spec| &expected[usize::from(spec.parameters.adapter_set.is_some())]);
    for (count, passes, alone) in [(5, 2, 0), (4, 2, 0), (3, 1, 1), (2, 0, 2)] {
        let ids: Vec<_> = (1..=count).map(ServingSessionId::new).collect();
        let specs = ids.iter().zip(&specs).map(|(id, spec)| {
            let mut spec = spec.clone();
            spec.request.id = *id;
            (spec, None)
        });
        let clock = SystemServingClock::new();
        let mut executor = StepServingExecutor::new(&mut model, 32, specs, &clock);
        let token = |outcome: StepOutcome| match outcome {
            StepOutcome::Token(token) => token,
            other => panic!("{other:?}"),
        };
        for (id, expected) in ids.iter().zip(&expected) {
            let whole = PrefillChunk {
                session: *id,
                start_position: 0,
                len: prompt.len(),
                completes_prefill: true,
            };
            let first = executor.prefill(&whole).expect("the prompt is complete");
            assert_eq!(token(first), expected[0], "{id}");
        }
        let ran = executor.decode_together(&ids);
        assert_eq!(executor.shared_passes, passes, "{count} sessions");
        for (id, expected) in ids.iter().zip(&expected) {
            let second = match ran.get(id) {
                Some(millis) => executor.select_decoded(*id, *millis),
                None => executor.decode(*id),
            };
            assert_eq!(token(second), expected[1], "{id}");
        }
        assert_eq!(ids.len() - ran.len(), alone, "{count} sessions");
    }
}

/// A row past what a session's history may hold is refused when its token
/// commits, as after a step of its own. The other sessions of the pass commit
/// theirs.
#[test]
fn a_row_that_cannot_commit_stops_no_other_session() {
    let mut model = loaded_model();
    let mut sessions = prefilled(&mut model, &PROMPTS[..1], 22);
    sessions.extend(prefilled(&mut model, &PROMPTS[1..2], 28));
    let mut refused = None;
    // The history holds the 32 rows of the model's context.
    for _ in 10..=32 {
        let rows = together(&mut model, &mut sessions).expect("a shared pass");
        let mut commits = sessions.iter_mut().zip(rows).map(|(session, row)| {
            let token = greedy_token_from_logits(&row).expect("a token");
            model.step_commit(session, token)
        });
        let first = commits.next().expect("two sessions");
        commits.next().expect("two sessions").expect("it has room");
        if let Err(error) = first {
            refused = Some(error);
            break;
        }
    }
    assert!(
        matches!(&refused, Some(InferenceApiError::KvCacheUnavailable { .. })),
        "{refused:?}"
    );
    assert_eq!(sessions[0].phase(), FirstNativeStepPhase::DecodePending);
    let other = sessions[1].committed_tokens().to_vec();
    let expected = step_tokens(&mut model, PROMPTS[1], 28);
    assert_eq!(other, expected[..other.len()]);
    model
        .step_decode(&mut sessions[1])
        .expect("the other goes on");
}
