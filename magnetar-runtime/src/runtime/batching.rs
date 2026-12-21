//! Continuous batching admission and scheduling on the Runtime.

use super::*;

impl Runtime {
    pub fn create_continuous_batch(&mut self, policy: BatchingPolicy) -> BatchId {
        self.batching.create_batch(policy)
    }

    pub fn admit_generation_to_batch(
        &mut self,
        batch: &BatchId,
        request: &GenerationRequest,
    ) -> Result<BatchSlotId, BatchingError> {
        request
            .validate()
            .map_err(|error| BatchingError::BatchAdmissionRejected {
                reason: error.to_string(),
            })?;
        self.batching
            .admit_operation(batch, BatchAdmission::from_generation(request))
    }

    pub fn schedule_batch_prefill(
        &mut self,
        batch: &BatchId,
        max_slots: usize,
    ) -> Result<BatchExecutionStep, BatchingError> {
        self.batching.schedule_prefill(batch, max_slots)
    }

    pub fn schedule_batch_decode(
        &mut self,
        batch: &BatchId,
        max_slots: usize,
    ) -> Result<BatchExecutionStep, BatchingError> {
        self.batching.schedule_decode(batch, max_slots)
    }

    pub fn batch_memory_admission(
        &self,
        batch: &BatchId,
        estimate: &BatchMemoryEstimate,
    ) -> Result<MemoryAdmissionDecision, BatchingError> {
        let mut request = self.batching.memory_admission_request(batch, estimate)?;
        request.pressure = self.memory.pressure_snapshot();
        Ok(self.memory.admit(request))
    }
}
