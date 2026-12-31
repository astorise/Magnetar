//! The next pass of the sessions that share one, begun as soon as their tokens
//! are known (`launch-the-next-pass-early`). The Device runs it while the host
//! commits those tokens, reports them and prepares the pass, which it then only
//! has to read.

use super::*;
use crate::first_native_runtime::engine::RecordedDecodeStep;

/// The replay of a recorded pass that the Device was given and whose results
/// nobody has read. Dropping it waits for the Device: what comes next may free
/// what the pass reads or write over it.
pub(super) struct PassAhead {
    executor: Arc<dyn ProviderExecutionApi>,
    capture: StepCaptureId,
    logits: TensorResourceId,
    inputs: Vec<HostTensor>,
    stores: Vec<(TensorResourceId, TensorResourceId)>,
    running: bool,
}

impl PassAhead {
    /// Begins the pass of `inputs` over `stores` on the Device. `None` when the
    /// Provider refuses it: the pass then runs in its turn, which finds out why.
    pub(super) fn begin(
        recorded: &RecordedDecodeStep,
        inputs: Vec<HostTensor>,
        stores: Vec<(TensorResourceId, TensorResourceId)>,
    ) -> Option<Self> {
        let written = (recorded.inputs.iter().cloned())
            .zip(inputs.iter().cloned())
            .collect();
        (recorded.executor)
            .replay_step_on(&recorded.capture, written, &stores)
            .ok()?;
        Some(Self {
            executor: Arc::clone(&recorded.executor),
            capture: recorded.capture.clone(),
            logits: recorded.logits.0.clone(),
            inputs,
            stores,
            running: true,
        })
    }

    /// Whether it is the replay of `recorded` with `inputs` over `stores`. The
    /// caller then reads its results, which waits for them.
    pub(super) fn is<'t>(
        mut self,
        recorded: &RecordedDecodeStep,
        inputs: impl Iterator<Item = &'t HostTensor>,
        stores: &[(TensorResourceId, TensorResourceId)],
    ) -> bool {
        let same =
            self.capture == recorded.capture && self.stores == stores && inputs.eq(&self.inputs);
        self.running = !same;
        same
    }
}

impl Drop for PassAhead {
    fn drop(&mut self) {
        // A Provider that panicked may do so again, and that would end the
        // process.
        if self.running && !std::thread::panicking() {
            let _ = self.executor.read_tensor_rows(&self.logits, 0, 1);
        }
    }
}
