## RENAMED Requirements

- FROM: `### Requirement: Kernel Registry Candidate Selection Is Provider-Ranked, Not Provider-Filtered By Affinity`
- TO: `### Requirement: Kernel Candidate Enumeration Is Distinct From Affinity Safe Selection`

## MODIFIED Requirements

### Requirement: Kernel Candidate Enumeration Is Distinct From Affinity Safe Selection

The Kernel Registry MAY list the kernels of every Provider for an Operator, each with the reason it is rejected, if it is. Listing SHALL NOT authorize execution. Before it ranks, selection SHALL exclude a revoked or inactive kernel, a delivered kernel that no pin names, a kernel of another Provider or Device than the request is bound to, and one that does not fit the request's Operator version, data types, layouts, shapes or memory classes. A caller SHALL NOT have to repair the choice. A request bound to a Provider that has no kernel for the Operator, while another Provider has one, SHALL be refused, and SHALL NOT be served by that other Provider. A request bound to no Provider SHALL rank the kernels of every Provider, except delivered ones: these serve only a request bound to their Provider.

- **Status:** the refusal gives the reason of the first kernel in the list. For a Provider without a kernel that is `ResourceAffinityConflict`, unless that first kernel is revoked or inactive. Of the memory constraints, selection filters the memory class only; it does not compare what a kernel needs with the memory that is free. Nothing moves a tensor to make a kernel eligible: a caller that moves one asks again with its new affinity. To refuse rather than to use another Provider is the tech lead's decision under the owner's delegation, not ratified by the owner (astorise/Magnetar#763).

#### Scenario: Faster foreign Provider conflicts with live residency

- **GIVEN** a request bound to Provider A and a better ranked kernel of Provider B
- **WHEN** the registry selects a kernel
- **THEN** B's kernel is excluded before the ranking, and A's is selected

#### Scenario: Bound Provider without a kernel for the operator

- **GIVEN** a request bound to Provider C, and active kernels of Providers A and B only for its Operator
- **WHEN** the registry selects a kernel
- **THEN** the request is refused with `ResourceAffinityConflict`, and no kernel of A or B is selected

#### Scenario: Diagnostic enumeration across Providers

- **WHEN** a tool asks for the candidates of a request
- **THEN** the kernels of every Provider are listed with the reason of each rejection, and the list dispatches nothing
