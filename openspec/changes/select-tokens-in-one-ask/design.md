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

`Qwen2.5-0.5B-Instruct` through Magnetar-server on one RTX 3060, clients that ask one question after the other and whose tokens are drawn, 25 s for each number of clients. One job ran both versions three times each, in the order before, after, after, before, before, after ([run 52915214280](https://github.com/astorise/Magnetar/actions/runs/52915214280)). Before asks for each row by itself, with the CUDA Provider at 7c456f3; after is this change with the CUDA Provider at a704367.

| Clients | Tokens per second, before | After | Change of the mean |
| --- | --- | --- | --- |
| 1 | 227.1, 226.8, 226.5 | 227.2, 226.9, 226.6 | none |
| 2 | 374.0, 372.5, 373.0 | 374.4, 374.0, 373.6 | +0.2 % |
| 4 | 603.3, 597.9, 594.5 | 608.0, 604.1, 605.3 | +1.2 % |
| 8 | 655.8, 650.7, 660.7 | 660.5, 661.5, 666.3 | +1.1 % |

The gain is small, and at eight clients it is close to the spread between two turns. The time the host waits for a pass and its tokens tells it better (median, three turns): 4.24 to 4.26 ms before and 4.20 to 4.21 ms after at four clients, 6.55 to 6.58 ms and 6.44 to 6.47 ms at eight. So one more round trip costs about 0.015 ms once the pass has ended, far less than what the drawn step of a session alone let expect. It is below the 10 % that decision A3 asks of an optimization. This one costs no quality and no memory, and rows with a constraint build on it (`mask-rows-on-the-device`).

The 24 greedy answers asked before the load, four at a time, are the same in the six turns.

## Risks

- A row that is refused by the Provider, for columns out of order for example, no longer stops at its own ask. The Provider then asks for each row alone, so that the rows before it keep their answers.
