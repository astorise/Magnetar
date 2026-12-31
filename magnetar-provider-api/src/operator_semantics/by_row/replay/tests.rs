use super::*;
use magnetar_core::*;
use magnetar_kernel::*;

fn id(name: &str) -> TensorResourceId {
    TensorResourceId::new(name)
}

fn invocation(operator: &str, inputs: &[(&str, &[u64])], output: &str) -> KernelInvocation {
    let affinity = || ResourceAffinity::new(FallbackClass::Transparent);
    let resource = |(name, shape): (&str, &[u64])| {
        let descriptor = TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.to_vec()),
            DTypeDescriptor::portable(ComputeDType::Float32),
        );
        KernelResource::new(
            TensorResourceDescriptor::new(id(name), descriptor, affinity()),
            KernelMemoryClass::Host,
        )
    };
    let operator = OperatorId::magnetar(operator, 1, OperatorFamily::Attention);
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new(output),
        operator.clone(),
        KernelId::new(
            ProviderBinding::new("test"),
            operator.name(),
            CapabilityVersion::new(1, 0, 0),
            operator.clone(),
            KernelOperatorVersionRange::exact(1),
            KernelImplementationFamily::TestFixture,
        ),
        ProviderBinding::new("test"),
        affinity(),
    )
    .with_output(resource((output, &[2, 32])));
    for input in inputs {
        invocation = invocation.with_input(resource(*input));
    }
    invocation
}

/// Two rows over stores of 8 and 5 rows, in two layers.
fn captured() -> CapturedRowStores {
    let mut stores = CapturedRowStores::default();
    stores.capture(&invocation(
        "rope-by-row",
        &[("q", &[2, 32]), ("positions", &[2])],
        "q.rotated",
    ));
    for layer in ["0", "1"] {
        let names = ["ka", "va", "kb", "vb"].map(|store| format!("{store}{layer}"));
        let mut inputs: Vec<(&str, &[u64])> = vec![
            ("q.rotated", &[2, 32]),
            ("k", &[2, 16]),
            ("v", &[2, 16]),
            ("positions", &[2]),
        ];
        let rooms: [&[u64]; 4] = [&[8, 16], &[8, 16], &[5, 16], &[5, 16]];
        inputs.extend(names.iter().map(String::as_str).zip(rooms));
        stores.capture(&invocation("attention-by-row", &inputs, "attended"));
    }
    stores
}

fn at(positions: &[f32]) -> Vec<(TensorResourceId, HostTensor)> {
    let tensor = HostTensor::new([positions.len() as u64], positions.to_vec()).unwrap();
    vec![(id("positions"), tensor)]
}

/// The stores of a session in the place of those of row `row`.
fn instead(row: &str, session: &str) -> Vec<(TensorResourceId, TensorResourceId)> {
    ["k", "v"]
        .iter()
        .flat_map(|role| ["0", "1"].map(|layer| format!("{role}{{}}{layer}")))
        .map(|name| {
            (
                id(&name.replace("{}", row)),
                id(&name.replace("{}", session)),
            )
        })
        .collect()
}

/// `a` has 8 rows and `b` 5, as captured; `c` has 6 and `d` 5.
fn held(store: &TensorResourceId) -> Option<Vec<u64>> {
    match store.as_str().as_bytes() {
        [b'k' | b'v', session, b'0' | b'1'] => {
            let room = match session {
                b'a' => 8,
                b'b' | b'd' => 5,
                b'c' => 6,
                _ => return None,
            };
            Some(vec![room, 16])
        }
        _ => None,
    }
}

#[test]
fn a_replay_takes_other_stores_at_any_position() {
    let captured = captured();
    let both = [instead("a", "c"), instead("b", "d")].concat();
    let replay = captured.replay_on(&at(&[0.0, 4.0]), &both, held).unwrap();
    let positions = |rows: &[f32]| captured.positions(&replay, &at(rows));
    assert_eq!(positions(&[0.0, 4.0]), Ok(vec![0, 4]));
    // The stores stay in place for the next replays, up to their own ends.
    assert_eq!(positions(&[5.0, 3.0]), Ok(vec![5, 3]));
    assert!(positions(&[6.0, 3.0]).unwrap_err().contains("row 0"));
    assert!(positions(&[5.0, 5.0]).unwrap_err().contains("row 1"));
    assert_eq!(replay.stores[&id("ka1")], (id("kc1"), vec![6, 16]));
    assert_eq!(replay.stores[&id("vb0")], (id("vd0"), vec![5, 16]));
    // The ones in no pair are the captured ones, and rows may trade theirs.
    let one = captured.replay_on(&at(&[7.0, 0.0]), &instead("b", "d"), held);
    assert_eq!(one.unwrap().stores[&id("ka0")].0, id("ka0"));
    let same = captured.replay_on(&at(&[7.0, 4.0]), &[], held).unwrap();
    assert!(
        same.stores
            .iter()
            .all(|(captured, (store, _))| captured == store)
    );
    assert_eq!(captured.row_of(&id("vb1")), Some(1));
    assert_eq!(captured.row_of(&id("k")), None);
}

#[test]
fn a_replay_refuses_stores_its_launches_do_not_fit() {
    let captured = captured();
    let refused = |inputs: &[_], stores: &[_], why: &str| {
        let refusal = captured.replay_on(inputs, stores, held).unwrap_err();
        assert!(refusal.contains(why), "{refusal}");
    };
    let start = at(&[0.0, 0.0]);
    refused(&start, &instead("b", "c"), "does not fit");
    refused(&start, &instead("a", "gone"), "no store 'k");
    refused(&start, &instead("a", "b"), "serves two rows");
    refused(&start, &instead("c", "a"), "no store of the captured pass");
    refused(
        &at(&[6.0, 0.0]),
        &instead("a", "c"),
        "no room for a row at 6",
    );
    refused(&at(&[0.0, 5.0]), &[], "no room for a row at 5");
    refused(&at(&[0.0]), &[], "positions");
    refused(&at(&[0.5, 0.0]), &[], "not a row position");
    refused(&[], &[], "once");
    refused(&[start.clone(), start.clone()].concat(), &[], "once");
    // A row has the room of its smallest store, whichever it is.
    for smallest in ["ka0", "va1"] {
        let short = |store: &TensorResourceId| {
            let room = held(store)?;
            Some(vec![room[0] - u64::from(store == &id(smallest)), room[1]])
        };
        assert!(captured.replay_on(&at(&[6.0, 0.0]), &[], short).is_ok());
        assert!(captured.replay_on(&at(&[7.0, 0.0]), &[], short).is_err());
    }
    let narrow = |store: &TensorResourceId| held(store).map(|room| vec![room[0], 8]);
    assert!(captured.replay_on(&start, &[], narrow).is_err());
}

/// A pass whose other operators read a store, or that takes its rows from two
/// tensors, or that has no by-row operator, is not replayed on other stores.
#[test]
fn a_replay_needs_a_pass_whose_stores_are_only_the_rows() {
    let start = at(&[0.0, 0.0]);
    let other = instead("a", "c");
    for (read, written, replaced, own) in [
        ("ka0", "copy", false, false),
        ("kc0", "copy", false, true),
        ("k", "ka0", false, false),
        ("k", "kc0", false, true),
        ("k", "copy", true, true),
    ] {
        let mut pass = captured();
        pass.capture(&invocation("concat", &[(read, &[8, 16])], written));
        let taken = |stores: &[_]| pass.replay_on(&start, stores, held).is_ok();
        assert_eq!(taken(&other), replaced, "{read} to {written}");
        assert_eq!(taken(&[]), own, "{read} to {written}");
    }
    let mut two = captured();
    two.capture(&invocation(
        "rope-by-row",
        &[("k", &[2, 16]), ("others", &[2])],
        "k.rotated",
    ));
    assert!(two.replay_on(&start, &[], held).is_err());
    let mut none = CapturedRowStores::default();
    none.capture(&invocation(
        "matmul",
        &[("a", &[2, 32]), ("w", &[32, 8])],
        "b",
    ));
    assert!(none.replay_on(&start, &[], held).is_err());
}
