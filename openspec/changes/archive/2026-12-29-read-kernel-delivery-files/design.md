# Design

## Context

`verify_kernel_qualification` compares evidence with the bundle, the blob, the
operator, the architecture, the Provider version, the dtype, the layout, the
suite, the profile and the oracle. A `QualificationRecord` can say more, such as
a shape envelope, a compiler fingerprint or several dtypes. Records reach their
status through transitions only.

## Decisions

**The document holds what a delivery compares, and no more.** Other fields would
be read by nothing. The dtypes are the two that a delivery prepares, and the one
layout is the contiguous one.

**The writer refuses what the document cannot say.** It reads back its own output
and compares it with the evidence. Evidence limited to some shapes does not
qualify a kernel for all of them, and dropping the limit would.

**Refusals are written too.** A rejected, revoked or expired record about the same
target outweighs a pass, so a bench must be able to hand it over. The reader takes
a new record through the transitions of a bench, and no status is set by hand.

**The document is not signed.** Evidence was never signed: the deployment answers
for its bench. The file has the standing of the trust store. Whoever writes it can
qualify a kernel, but trust and the execution permission are checked apart, before
it. A signature would need a key purpose of its own; nothing prevents adding one.

**Alternative: carry the evidence in the bundle.** The manifest can reference
evidence. But then the publisher vouches for the bench, and evidence is about a
Provider version that the publisher does not know. Rejected for this use.

**One reader for the three documents.** Size limit, duplicate keys and nesting, then
an object with named fields, the schema, and no unknown field. It was written for
the campaign result, which keeps its own refusals.

## Risks

- A file left behind after a Provider update qualifies nothing: the evidence names
  the Provider version, and the delivery refuses it.
- The operator is read from the evidence, so a wrong file asks for a wrong operator.
  The manifest must bind the operator, so the delivery is refused.
