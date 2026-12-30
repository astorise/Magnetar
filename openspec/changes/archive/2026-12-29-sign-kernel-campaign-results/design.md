# Design

## Context

The document (`magnetar.kernel-campaign-result.v1`), its checks and the promotion
rules exist. `KernelTrial` measures a candidate against what serves on a loaded
model. `AbEvidence` cannot be built by hand outside the Runtime crate, so that a
promotion always rests on a measurement or on a signature. What lacks is the
path from the first to the document, and the signature.

## Decisions

### D1. The trial makes the document

`KernelTrial::campaign_result` builds the result from the trial's own comparison
and from the manifest digests of its two arms. A host cannot give other figures
to it. The fields of `KernelCampaignResult` stay public, as the parser needs, so
this guards against mistakes, not against the signer: a signed figure is the
signer's word, as before.

The free memory of the measuring machine is left out: the host that submits the
result gives its own. A trial whose candidate is the built-in kernels gives no result,
since the document names a bundle.

### D2. Writer and parser share one type

The document is written from the structures it is parsed into, and a test reads
back what is written. A second description of the format would drift.

### D3. The signature is a second file

What is signed is the exact bytes of the document, so the signature cannot be
inside it. Its JSON has the field names of a kernel manifest's signature
(`algorithm`, `key_id`, `signed_digest`) and the signature itself in hex.

### D4. Signing is a separate program

`kernel-execution-trust` forbids a private key in the Runtime or a Component. The
tool holds it for the time of one signature. It parses the document first with
the Runtime's parser, and refuses one that asks for a privilege. So this key,
which an operator may also trust for bundles, signs through this tool nothing
that is not a campaign result.

The key is read from a PKCS#8 PEM file, which `openssl genpkey -algorithm
ed25519` writes. The alternative, a raw 32-byte seed, needs no new crate, but no
usual tool makes or stores keys that way. The tool does not make keys, and does
not check the permissions of the file: a key mounted from a Kubernetes secret is
often readable by all in its container.

It writes to a new file only. An output path typed in place of the key's would
otherwise destroy the key.

### D5. `verify` uses the operator's trust store

It calls the function that `submit_campaign_result` starts with, so the two
cannot come to differ. An operator learns before a submission whether the key is
authorized, whether the candidate's manifest is revoked, and whether a privilege
is asked for. It says nothing of what depends on the Runtime: a document already
promoted, the target, the bundle in force, the delivery and its signer, the
promotions.

## Risks

- A key authorized without a purpose can sign both bundles and results. An
  operator narrows it with the `purposes` of its entry in the trust store, which
  the submission and the tool's `verify` both check.
- Nothing in the document says when it was measured. It names what it was
  measured against, and is refused once that no longer serves.

## Not here

A program that loads a model and runs trials for an operator. The hosts are in
`astorise/Magnetar-server` and `astorise/Magnetar-cli`.
