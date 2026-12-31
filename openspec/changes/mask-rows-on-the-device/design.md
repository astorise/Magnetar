## Decisions

### D1. One bit for each column, in the request of a row

`RowSelectionRequest` has an optional `allowed` list of 64-bit words, one bit for each column of the row. A column whose bit is 0 is not eligible: it is neither the best one, nor a candidate, nor one of the columns returned whatever their score. The output constraints already keep their allowed tokens in this form, one list for each state, so nothing is built at each step.

The two older methods, which look at one row, do not take the list. The default of `select_rows` answers nothing for a row that names one, and the Runtime reads its logits as before.

The bits go up with the rest of the request: 19 KB a row for a vocabulary of 151,936, against 608 KB of logits down.

### D2. When few tokens are allowed, the Provider returns them all

The Provider returns the columns near the best score, and the Runtime checks that those left out cannot count. That check needs a cut, so a draw that neither top-k nor top-p bounds always read its row.

A constraint often leaves few tokens: a digit, a quote, one of the names of a schema. Up to 256 allowed tokens, the Runtime asks for all of them, with a margin that no score is below. Nothing is left out, so the host applies the request's rules to them and gets what the whole row gives, for a greedy step with its probability as well as for any draw. If a column is missing from the answer, its score is not finite and the row is read.

### D3. The answers are checked against the list

The Runtime uses no column that the list does not allow. A Provider that ignored the list would have its answer refused, and the step would be selected on the host.

A token selected on the Device goes through the constraint like any other: the constraint moves to its next state with it, and ends the output or the session as before. When the constraint allows no token at all, nothing is asked, and the selection on the host reports it.

## Alternatives

- **Exclude the tokens as ranges.** The ranges that exist would do for a constraint that allows an interval of tokens. The tokens that start with a digit are spread over the vocabulary, and the ranges between them would be longer than the bits.
- **Send the allowed columns when they are few.** The request would be smaller, by up to 18 KB a row, and the kernels would read those scores only. The search over a row takes far less than the pass it follows, so this can wait for a measurement that shows it.
- **Keep the bits on the Device for each state of a constraint.** It would save their upload, for memory that has to be admitted and freed.

## Measurement

MEASURE

## Risks

- A request with a mask of another length than its logits is refused by the Provider and read on the host, which reports it.
