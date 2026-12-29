## RENAMED Requirements

- FROM: `### Requirement: Kernel Registry Candidate Selection Is Provider-Ranked, Not Provider-Filtered By Affinity`
- TO: `### Requirement: Kernel Candidate Enumeration Is Distinct From Affinity Safe Selection`

## MODIFIED Requirements

### Requirement: Kernel Candidate Enumeration Is Distinct From Affinity Safe Selection

Kernel Registry MAY enumerate structurally compatible candidates across registered Providers for diagnostics. Enumeration SHALL NOT authorize execution. Production selection SHALL filter hard trust, ResourceAffinity, Device and dtype/layout constraints before performance ranking; a caller SHALL NOT be required to repair an unsafe top-ranked selection. A request bound to a Provider that has no Kernel for the operator SHALL be refused with `CandidateIncompatible { ResourceAffinityConflict }` and SHALL NOT be served by a Kernel of another Provider, including its built-in Kernels (fail closed). This decision for issue #763 was recorded by the tech lead under the owner's delegation; it is not ratified by the owner.

#### Scenario: Faster foreign Provider conflicts with live residency

- **GIVEN** live tensor affinity bound to Provider A and a faster candidate on Provider B
- **WHEN** production selection runs
- **THEN** B is excluded before ranking and only an eligible candidate may dispatch

#### Scenario: Bound Provider without a kernel for the operator

- **GIVEN** a request bound to Provider C and only Kernels of Providers A and B for the operator, with B ranked first
- **WHEN** production selection runs
- **THEN** the request is refused with `CandidateIncompatible { ResourceAffinityConflict }` and no Kernel of A or B is selected

#### Scenario: Diagnostic enumeration across Providers

- **WHEN** tooling requests all structurally compatible kernels
- **THEN** both Providers may be listed with eligibility reasons and listing does not grant dispatch authority
