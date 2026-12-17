//! Compute execution plan validation and scheduling on the Runtime.

use super::*;

impl Runtime {
    pub fn validate_compute_execution_plan(
        &self,
        plan: &ComputeExecutionPlan,
    ) -> Result<(), ComputePlanningError> {
        if plan.graph
            != plan.memory_plan.graph.clone().ok_or_else(|| {
                ComputePlanningError::InvalidExecutionPlan {
                    reason: "execution plan memory plan is not tied to a graph".into(),
                }
            })?
        {
            return Err(ComputePlanningError::InvalidExecutionPlan {
                reason: "execution plan graph does not match memory plan graph".into(),
            });
        }
        if self.providers.provider(plan.provider.as_str()).is_none() {
            return Err(ComputePlanningError::ProviderUnavailable(
                plan.provider.clone(),
            ));
        }
        if let Some(device) = &plan.device
            && self.device(device.id()).is_none()
        {
            return Err(ComputePlanningError::DeviceUnavailable(device.clone()));
        }
        let step_ids = plan
            .steps
            .iter()
            .map(|step| step.id.as_str())
            .collect::<BTreeSet<_>>();
        for step in &plan.steps {
            for dependency in &step.dependencies {
                if !step_ids.contains(dependency.as_str()) {
                    return Err(ComputePlanningError::InvalidExecutionPlan {
                        reason: format!(
                            "step '{}' has unresolved dependency '{}'",
                            step.id, dependency
                        ),
                    });
                }
            }
            if step.provider != plan.provider {
                return Err(ComputePlanningError::InvalidExecutionPlan {
                    reason: format!(
                        "step '{}' migrates provider from '{}' to '{}'",
                        step.id, plan.provider, step.provider
                    ),
                });
            }
        }
        if plan
            .inputs
            .iter()
            .any(|input| input.resource.is_some() && input.affinity.provider().is_none())
        {
            return Err(ComputePlanningError::InvalidExecutionPlan {
                reason: "tensor resource inputs must retain Provider affinity".into(),
            });
        }
        Ok(())
    }

    pub fn scheduler(&self, capacity: usize) -> Scheduler {
        Scheduler::new(SchedulingPolicy::Fifo, capacity)
    }

    pub fn validate_scheduler_plan(
        &self,
        plan: &ComputeExecutionPlan,
    ) -> Result<(), ComputePlanningError> {
        if !plan.is_validated() {
            return Err(ComputePlanningError::InvalidExecutionPlan {
                reason: "scheduler accepts only validated execution plans".into(),
            });
        }
        self.validate_compute_execution_plan(plan)?;
        if !plan.constraints.iter().any(|constraint| {
            matches!(constraint, ExecutionConstraint::NoImplicitProviderMigration)
        }) {
            return Err(ComputePlanningError::InvalidExecutionPlan {
                reason: "execution plan must forbid implicit Provider migration".into(),
            });
        }
        Ok(())
    }

    pub fn schedule_compute_execution(
        &self,
        scheduler: &mut Scheduler,
        plan: ComputeExecutionPlan,
    ) -> Result<ScheduledOperationId, SchedulerError> {
        scheduler.schedule(self, plan)
    }
}
