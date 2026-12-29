# operational-optimization-campaigns Specification

## ADDED Requirements

### Requirement: Campaign Results Come From A Finished Trial

A finished kernel trial SHALL give its campaign result: the figures of its own comparison, its hardware target, and the manifest digests of its candidate and of what served. The result SHALL ask for no execution privilege and SHALL leave out the free memory of the measuring machine. An unfinished trial, one whose arms are not comparable, and one whose candidate is the built-in kernels SHALL give none. The document written for a result SHALL be read back unchanged by the parser of the Runtime that decides it.

- **Status:** no program of this repository runs a trial for an operator: a host does, through the library.

#### Scenario: A measurement promotes a kernel on another Runtime

- **WHEN** a trial finds a candidate 11% faster, and its signed result is submitted to a second Runtime that holds the same bundles and serves the same one
- **THEN** the second Runtime decides on the figures that the trial measured, and promotes the candidate

#### Scenario: The built-in kernels have no document

- **WHEN** a trial measured the built-in kernels as its candidate
- **THEN** it gives no campaign result, and says why

### Requirement: Campaign Results Are Signed Outside The Runtime

A separate program SHALL sign a campaign result with the private key of whoever measured it. The Runtime and its Components SHALL read no private key. The program SHALL sign only a document that the Runtime's parser accepts and that asks for no execution privilege. It SHALL write the signature beside the document, which it SHALL leave unchanged, and SHALL overwrite no file. It SHALL also check a signature against the trust store of an operator, by the rules of the Runtime.

- **Status:** `tools/campaign-result`. It reads an Ed25519 key in PKCS#8 PEM, unencrypted, and makes no key. Its check says nothing of what depends on the Runtime that decides: a document already promoted, the target, the bundle in force, the delivery, the promotions.

#### Scenario: A signed document is altered

- **WHEN** one byte of a document changes after its signature
- **THEN** both the program's check and the Runtime refuse it

#### Scenario: Something else is given to sign

- **WHEN** the program is given a kernel manifest, or a campaign result that asks for a privilege
- **THEN** it signs nothing

## MODIFIED Requirements

### Requirement: C08 External optimization campaign boundary

A tool outside the Runtime MAY hand it a campaign result: a signed JSON document (`magnetar.kernel-campaign-result.v1`) with a candidate's digest and what was measured of it, and no kernel. The Runtime SHALL decide on its figures as on its own evidence, and only after it checked the document. It SHALL refuse a document that is malformed or unsigned, signed by an unauthorized or revoked key, already promoted in this Runtime, or that asks for any execution privilege. It SHALL refuse one measured on another hardware target than the promotions, or against another bundle than the one in force. It SHALL refuse one whose candidate was not delivered to this Runtime or is revoked, and one for an Operator whose promotions are held or not started. A refusal SHALL change neither what serves nor the promotions.

- **Status:** the figures are the signer's word, and the Runtime does not measure again. The qualification checked is that of the candidate's delivery. The documents already promoted are remembered as long as the Runtime lives. This path ran on an RTX 3060 with a real checkpoint (run 52476525818), where the result showed no gain and was not promoted. A signed result promoted its candidate with a scripted Provider only, and none was carried to a second machine.

#### Scenario: C08 Qualified execution

- **WHEN** a signed campaign result shows a significant gain of 11% for a delivered candidate, on the target of the promotions and against the bundle in force, and meets every other rule of the promotion policy
- **THEN** the candidate is promoted, and the record keeps the figures of the document

#### Scenario: C08 Ineligible or failed execution

- **WHEN** a campaign result is unsigned, was measured against a bundle no longer in force, names a revoked candidate or asks for an execution privilege
- **THEN** it is refused, and what serves does not change
