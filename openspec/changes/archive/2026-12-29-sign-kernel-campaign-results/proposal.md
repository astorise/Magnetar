# Sign kernel campaign results

## Why

`Runtime::submit_campaign_result` decides a signed campaign result, and nothing
in this repository makes or signs one. Task 3.1 of the archived
`run-bounded-external-autotuning` stayed open for that reason, and its tests
sign documents they write by hand. An operator who measures a kernel on one
machine and serves on others has no way to carry the measurement across.

## What Changes

- A finished kernel trial gives its campaign result, and the Runtime crate writes
  the document that its own parser reads.
- The signature gets a JSON form, so that it can travel beside the document.
- `tools/campaign-result` signs a result with the measurer's private key, and
  checks a signature against an operator's trust store. The Runtime still sees
  public keys only.
- The parser refuses an array given for a structure. It read one in the order of
  the fields, and then never compared the schema.
- `decode_hex` refuses text that is not hex digits. It panicked on a non-ASCII
  character and accepted a sign.

## Capabilities

### Modified Capabilities

- `operational-optimization-campaigns`: where a campaign result comes from, and
  who signs it.

## Impact

- `magnetar-runtime` (`KernelTrial::campaign_result`,
  `KernelCampaignResult::document` and `verify`, `campaign_signature_document`,
  `parse_campaign_signature`), `magnetar-core` (`decode_hex`), the new
  `tools/campaign-result`, and the external kernel test of
  `integration-tests/production-loading`.
- New third-party crates, for the key format: `pkcs8`, `der`, `spki`,
  `pem-rfc7468`, `base64ct` (RustCrypto).
- No change to the document's schema. A Runtime refuses no document that names
  its fields and that it accepted before.
