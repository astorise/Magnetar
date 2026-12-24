# compiled-decode-programs Specification

## Purpose
This specification defines decode programs: the Runtime's replay, on the host, of the Kernel submissions a request's own decode steps made, without the work of dispatching each node again. It says when a program is built from two consecutive steps, that a replayed step gives what the per-node step gives, what ends a program, whose error a failure in a replayed step is, and how programs are turned off and counted. It does not cover a step captured on the Device, state buffers in pairs or preparation at load, which decision I5 of `docs/owner-decisions.md` leaves out. It comes from the change `compile-decode-programs-at-load`, archived on 2026-12-23.

Descoped by I5, on purpose (the "Outcome" section of the archived `design.md`), so these are not requirements of this spec: "Replay SHALL NOT allocate a resource per step" (a host replay allocates through the Memory Manager what the per-node step allocates; removing that is the work of a captured replay), the memory-admission scenario "Memory admission refuses the program" (a program holds no memory of its own), and the Provider in the program's keys (a program belongs to one request, and a Provider change moves the Kernel Registry revision that is compared). The discarded-attempt requirement stays, as its scenario above; only the paired-buffer wording of its captured form was dropped.
## Requirements
### Requirement: Decode programs built from a request's own steps

The Runtime SHALL build a decode program only from two consecutive decode steps of one request that it ran per node, and only when the Kernel submissions and the Provider-side copies of the two steps differ in nothing but: an integer attribute that advances with the position, the resource a recurrent state input or a copied KV history input reads, the first dimension of a KV resource, and the rows a node reads from a row table for the step's tokens. Any other difference SHALL decline the program for the request, which keeps running per node. A request whose steps a Provider's step capture replays SHALL NOT use a program. A Component SHALL NOT supply, select, inspect or receive a handle to a program.

- **Test status (Component clause):** partly tested. `the_component_graph_interface_exposes_no_decode_program_handle` (`magnetar-runtime/src/first_native_runtime/decode_program/tests.rs`) is a static guard: it checks that `magnetar-runtime/wit/model-component-graph.wit` names no program, and no WIT file in the repository does. It does not check the Rust host side, and it does not check "supply", "select" or "inspect". The rest of the clause is not tested.

#### Scenario: Two consecutive steps make a program

- **GIVEN** a request whose steps no step capture serves, on a Provider that keeps the step's values resident
- **WHEN** two consecutive decode steps have run per node
- **THEN** the Runtime builds a program from them, and the next step replays it

#### Scenario: A difference that no patch explains

- **WHEN** the two steps differ in another way, such as a value the host wrote for one of them
- **THEN** no program is built, the reason is kept, and every step of the request runs per node
- **Test status:** not tested. No test writes a host value between two steps and checks the decline or the kept reason.

### Requirement: A replayed step repeats the per-node step

A replayed step SHALL submit the same Kernels as the per-node step, in the same order and with the same memory admissions, and SHALL produce the same logits, KV rows and pending recurrent state. The recurrent state a replayed step produces SHALL be staged as pending and committed with its token, as on the per-node path, and discarding the attempt SHALL leave the committed state untouched. The states of a step SHALL be staged together or not at all. A row-table input SHALL be gathered for the tokens of the step at hand.

#### Scenario: Replayed steps equal per-node steps

- **GIVEN** a graph with recurrent state and copied KV history
- **WHEN** the same prompt is generated with programs and with every step run per node
- **THEN** each step gives the same logits and stages the same recurrent state, bit for bit on a Provider whose Kernels are deterministic, and the tokens are the same

#### Scenario: A discarded attempt

- **WHEN** an attempt is discarded, or a verification pass rejects drafts, after a replayed step
- **THEN** the committed state is the one before the attempt, and the next step gives the per-node step's result

#### Scenario: A table read by row

- **WHEN** a replayed step reads a row table
- **THEN** it reads the rows of its own tokens, not those of the steps the program was built from
- **Test status:** not tested as a scenario of its own. No test in `magnetar-runtime/src/first_native_runtime/decode_program/tests.rs` asserts which rows a replayed step reads. `replayed_steps_give_the_per_node_logits_and_state_bit_for_bit` (`integration-tests/production-loading/src/tests_decode_program_state.rs`) may reach the gather path indirectly: its embedding inputs change at every step, and it asserts that no program declines. That reading is from the code; the test was not run here.

### Requirement: A program does not outlive what it was built against

Before the first Kernel of a replayed step, the Runtime SHALL check that the Model Instance's mutation version and the Kernel Registry's revision are those the program was built under, and that every state and history it reads is present. The Kernel Registry's revision SHALL change whenever a Kernel stops being active, so that a program never submits a revoked Kernel. When a check fails, the step SHALL run per node, and a new program MAY be built from the steps that follow. A program SHALL be released with its request.

#### Scenario: The Model Instance changes between two steps

- **WHEN** the instance's mutation version changes after a program was built
- **THEN** the next step runs per node, the old program is never replayed again, and a program built afterwards comes from steps run under the new version

#### Scenario: A Kernel is revoked between two steps

- **WHEN** a Kernel the program submits is revoked after the program was built
- **THEN** no Kernel of the program runs, and the step gives the per-node step's outcome

#### Scenario: Another request follows

- **WHEN** a request is released and another one starts
- **THEN** the second request builds its own program and reads nothing of the first one's

### Requirement: An error in a replayed step is the step's error

An error the Provider or the Memory Manager reports once a replayed step has started SHALL be returned as the step's error, as on the per-node path, and SHALL NOT be hidden by running the step again. The program SHALL be dropped, and a retry of the failed step SHALL give the per-node step's result, whatever the failed replay had written.

#### Scenario: A Kernel fails in the middle of a replayed step

- **WHEN** a Kernel submission fails after others of the same replayed step have run
- **THEN** the step fails with that error, no program is held for the request, and a retry of the same step gives the logits of the per-node step

#### Scenario: The Memory Manager refuses in the middle of a replayed step

- **WHEN** the Memory Manager refuses an allocation of a replayed step, before its first Kernel or after some have run
- **THEN** the step fails with that error and is not run again behind it, no program is held for the request, and a retry once the memory is back gives the logits of the per-node step

#### Scenario: Recurrent state cannot be staged in full

- **WHEN** the copy of one of the step's recurrent states is refused after others have been copied
- **THEN** the step fails with that error, none of its states is pending or kept, and a retry of the same step reads the committed state

### Requirement: Disable control and observability

Decode programs SHALL be selectable per Model Instance, through `ProductionLoadedModel::set_decode_program` and, at load, `MAGNETAR_DECODE_PROGRAM=0`. The Runtime SHALL report how many programs were built, how many steps they replayed, how many requests were declined with the latest reason, and how many programs were invalidated. The per-node step SHALL stay the reference for equality.

#### Scenario: Programs are turned off

- **WHEN** programs are turned off for a Model Instance
- **THEN** every later step runs per node and no program is held for the instance
- **Test status:** the `set_decode_program` path is tested (`disabling_programs_drops_the_ones_held` in `decode_program/tests.rs`). The `MAGNETAR_DECODE_PROGRAM=0` path (`engine/step_replay.rs`, where the variable is read) is not tested: the real-export test only reads the variable and does not set it.

