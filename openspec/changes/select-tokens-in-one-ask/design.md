## Decisions

### D1. One call, answered up to the first row that is not settled

`select_rows` takes pairs of a row and what is looked for in it: a greedy column, with its excluded ranges and temperature, or the candidates of a drawn step. It returns the answers in order, and ends at the first row that has none. The Runtime uses the answers up to the first that does not settle its step, and reads the logits for the rows after it, as it did.

The default calls `select_greedy_column` and `select_sampling_candidates` for each row in turn and stops at the first `None`. A Provider that has them keeps its behaviour.

The Runtime now counts an attempt for every row of the pass, where it stopped counting at the first row that was not settled.

### D2. The kernels take a list of requests

The CUDA Provider had one kernel for a greedy step and two for a drawn one, each over one row. Both begin with the same search: the highest score among the columns that are allowed. One kernel now does it for every row, and a second one lists the candidates for the rows that want them. A row of blocks of the launch works for one request.

Everything goes up in one buffer: for each row, its number, what it looks for and where its lists are, then the lists. Everything comes down in one: the key of each row, then the head of each list of candidates with its first 512 pairs. A longer list costs a second download, as before.

A drawn step used to send one bit for each column of the vocabulary, 19 KB for 151,936 columns, which marked what it leaves out. The kernels now look a column up in the lists themselves, and only when its score would change the answer. The upload is 44 bytes a row and 4 bytes a listed column.

### D3. The same answers

The search compares the same keys as before, so ties go to the same column. Tests on hardware compare each row of a grouped ask with a selection by the host, with ties, scores that are not finite, excluded columns and rows without an answer.

## Alternatives

- **Ask from several threads.** The launches would overlap, but each still waits for its own download, and the Provider's stream is one.
- **Select in the captured pass.** The rules change with each token: what a penalty looks at grows, and a session may leave. The captured graph would have to be told.

## Measurement

MEASURE

## Risks

- A row that is refused by the Provider, for columns out of order for example, no longer stops at its own ask. The Provider then asks for each row alone, so that the rows before it keep their answers.
