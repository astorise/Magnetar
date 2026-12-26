//! Releasing the kernels a production model no longer uses.

use super::*;

/// The recordings go first: a Provider keeps a kernel that a capture launches,
/// and the Runtime gives its kernels back when it is dropped next.
impl Drop for ProductionLoadedModel {
    fn drop(&mut self) {
        if self.runtime.delivered_kernels().next().is_some() {
            self.step_replay.drop_all();
        }
    }
}

impl ProductionLoadedModel {
    /// Releases the delivered kernels nothing uses any more: replaced and no
    /// longer kept to swap back to, or revoked. The model calls this when a
    /// request ends and after a change of kernels; while nothing is replaced
    /// or revoked it costs one comparison.
    pub fn release_unused_kernels(&mut self) {
        if !self.runtime.kernel_release_pending() {
            return;
        }
        // A cached plan is no holder. A running request has its own copy.
        let in_force = self.runtime.kernel_registry().pins().id();
        self.graph_cache.retain_plans(in_force);
        // A recording goes before the kernel it launches.
        //
        // Recordings need no cap like the plan cache's 4 pin sets: each one is
        // kept only while its pin set is held, by the pins in force or by a
        // running request, and a drop runs after every swap, revocation and
        // pin change. A request's own recording goes when it ends
        // (`release_request_state`). `repeated_swaps_leave_nothing_behind`
        // (kernel_release_tests.rs) swaps 200 times, 100 of them to new
        // kernels, and checks that the recording counts do not grow.
        let dropped = self.runtime.drop_unheld_kernel_pin_sets();
        self.step_replay.drop_pin_sets(&dropped);
        self.runtime.release_unheld_kernels();
    }

    /// [`Runtime::end_kernel_rollback`], then releases what it frees.
    pub fn end_kernel_rollback(
        &mut self,
        operator: &crate::OperatorId,
    ) -> Option<crate::kernel_artifact_source::KernelBundleIdentity> {
        let kept = self.runtime.end_kernel_rollback(operator);
        self.release_unused_kernels();
        kept
    }

    /// [`Runtime::kernel_swap_report`] on this instance's Runtime.
    pub fn kernel_swap_report(&self) -> crate::KernelSwapReport {
        self.runtime.kernel_swap_report()
    }
}
