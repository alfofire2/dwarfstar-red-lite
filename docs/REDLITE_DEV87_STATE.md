# Red Lite dev87: the Qwen4 session state on disk

Status: **checked** on the Apple M4 Max 48 GiB (macOS 27.0.1), 2026-12-22, ISTA IQ3_S. Not released.

`redlite-qwen4-server` keeps one live state. A prompt that extends it, or the last prompt (the mark), is cheap; a second
conversation or a restart re-read the whole prompt, and an agent client sends about 13,000 tokens of system prompt and
tools every time. dev87 stores the state at chunk-aligned prompt positions on disk, as the Qwen3 server does since dev43
(`docs/REDLITE_DEV43_STATE_CACHE.md`), and restores the longest match.

## What a checkpoint holds

`rl_qwen4_metal_state_save` / `rl_qwen4_metal_state_load` (`native/redmetal_qwen4.m`) write the stream; the size at a
position is `rl_qwen4_metal_state_size`. Header, payload, an FNV hash of the payload.

| Part | Content |
|---|---|
| Header (`RLQ4ST01`, version 1) | layers, hidden, streams, vocabulary, KV heads, head size, indexer width and pool, attention layers, DeltaNet sizes, PLE ring length, MTP flag, position, ring position, the 4-id n-gram history, payload bytes |
| DeltaNet layers (every one) | the convolution history and the recurrent state, whole buffers |
| Attention layers, then the MTP block's with `--mtp` | K rows, V rows, the indexer's raw keys, its finished pooled blocks: positions `[0, position)` only (float32) |
| PLE ring | the whole ring |

Audit: the start was what `rl_qwen4_metal_mark` copies (DeltaNet states, PLE ring, n-gram history, positions), then every
buffer the decode and prefill paths read from an earlier position. The hyper-connection streams, the expert plans, the
attention scratch and the verify snapshots are written by a pass before it reads them (the residual is rebuilt from the
embedding at every token). The MTP block's `h_prev` lives in the server, so a server file ends with it (`hc * hidden`
floats) under `--mtp`. A stream made with MTP rows is refused by a load without them and the other way round. The model-free
test `redlite-qwen4-metal-test` (state stream test, four cases: kpool 2 and 4, MTP rows on and off) saves after a prefill,
steps 10 more tokens, loads over a session holding other tokens, and requires the same 10 logits rows bit for bit (and the
MTP block's), twice more after a reset; a stream cut short, a stream ending inside its payload (the session is left
reset), a flipped payload byte (hash), a header of another model and the other MTP setting are all refused.

## The file

The store is `redlite_native_statecache.c` of dev43, now with a generic part (`rl_statekey`, `rl_statecache_find` /
`_open` / `_create` / `_commit` / `_trim`) that the Qwen3 engine path uses too: `DIR/<model tag>-<ids hash>.rlst`, header
(magic `RLSTQ4V1`, model tag, build tag, chunk, ids, vocabulary, extra word = `hc * hidden` under `--mtp`, payload bytes),
the ids, the state stream, the host floats. The model tag hashes the two file sizes (model and n-gram table) and the
shape; the build tag changes with every build of the server; the chunk is `--batch`. A file that does not match, or whose
length is not the header's, is ignored; one that fails to load is deleted. Every size is checked against the header and
the file length before it is used. `--state-max-mib` (default 8192) trims the directory, least recently used first.

## When

- A request whose prompt neither extends the live state nor returns to the mark looks in the store for the longest prefix
  strictly shorter than the prompt (the last token's logits come from the prefill), loads it and prefills the rest.
- That prefill stores two checkpoints (skipped when the file exists): at the largest position on the grid at or before
  the **first user turn** (system prompt and tools: a new task with the same system prompt and tools hits it) and at the
  largest position on the grid before the end. The grid is 512 tokens (the chunk, when `--batch` is smaller): since the
  default chunk became 2048 ([DEV87 prompt](REDLITE_DEV87_PROMPT.md)) the grid no longer is the chunk, so a system
  prompt shorter than 2048 tokens keeps its checkpoint. A chunk ends at each checkpoint position, with or without
  `--state-dir`, and only from a start on the grid (0 or a restored checkpoint): a restored run, the run that stored
  and a cold run on a server without the store ingest the same chunks.
- The first user turn is found in the ids: the first `<|im_start|>` followed by `user`. Control tokens come only from the
  template (message text, tool results and the system prompt are encoded as data since the data-spans change), so no
  second render and no search in the text is needed, and a "user" line inside the system prompt cannot match.
- Without `--state-dir` nothing changes (mark, rewind and prefix reuse as before). The in-memory paths store nothing.

## Size

Float32 K/V, no compression. Measured from the files at 5632 and 7168 tokens: **50.7 KiB per token with `--mtp`, 46.7
KiB without** (ten attention layers; the MTP block adds 4 KiB), plus a constant 64 MiB (60 MiB without `--mtp`) for the
DeltaNet states. A 13,000-token checkpoint is about **708 MiB with `--mtp` (653 MiB without)**; a conversation with a
system checkpoint and an end checkpoint is about 1.2 GiB, so the default 8 GiB holds some six conversations. Writing 419
MiB took 60 to 115 ms.

The cheapest reduction (not implemented): store the end checkpoint as a delta over the system checkpoint (only the K/V
rows and the pooled blocks past it, plus the whole recurrent part), which saves most of the system prompt's share in the
common case and loses nothing. Half-precision K/V on disk would halve the rows but is lossy (the live cache is float32), so
the restored state would not be the cold one; that needs a float16 cache first (dev75's `--kv f16` for Qwen3).

## Checks (Apple M4 Max 48 GiB, 2026-12-22)

- `redlite-qwen4-metal-test`: the four state stream cases above OK, no compiler warning.
- `python3 scripts/dev/qwen4_server_check.py MODEL --ple TABLE --state` and with `--mtp`: `QWEN4 STATE CHECK: YES`. A
  system prompt of about 5,650 tokens plus a tool and a question of 1,000 tokens (7,194 prompt tokens), greedy: A, B, A on
  one server restored A's 7,168-token checkpoint (25 tokens prefilled); after a restart the same request restored the same
  7,168 tokens with the same text; a second question on A's system prompt and tool restored the 5,632-token system
  checkpoint and its answer equals a server without `--state-dir`. Time to first token, as an observation only (elapsed
  times are not benchmarks, and the machine's GPU ran at about half its usual speed in most runs of that day): cold 18.4 to
  22.3 s, restored from the end checkpoint 0.37 to 0.55 s, restored from the system checkpoint (1,560 tokens prefilled)
  4.8 s. A later run of the same check in the machine's faster state: cold 9.7 s, end checkpoint 0.28 and 1.2 s, system
  checkpoint 2.3 s.
- `qwen4_server_check.py MODEL --ple TABLE --mtp`: `QWEN4 SERVER CHECK: YES (--mtp --mtp-depth 1)`.
- `qwen4_metal_check.sh MODEL` at `REDLITE_QWEN4_CACHE_MIB=18432`: every line OK (decode, four prefill sizes, greedy chat, MTP verify at depth 1 and 2, `--mtp` and `--mtp-depth 2` text).
- `make test` (206 pass). The Qwen3 server's `--state-dir` path now runs on the shared store code: `server_check.py --state-restart` on the IQ2_XXS file, `SERVER STATE CHECK: YES` (4096 of 4212 tokens restored, identical answer).

## Privacy of the directory

A checkpoint holds the ids of the prompt it was taken from (the conversation's text) and the state computed from them.
They are also loaded as session state, so a file planted by someone else would steer the model. The files are created
with mode 0600, and the store works only in a directory that the current user owns and that group and others cannot
write (`rl_statecache_dir_ok`); a file must be a regular file of the same user. In any other directory the Qwen4 server
refuses to start; the Qwen3 server and `redlite-generate`, which share the store, warn and neither store nor restore.

## Scope boundary

- Checkpoints are written only by a prefill that starts from nothing or from a restored checkpoint, as dev43; a long
  conversation that grows through the in-memory reuse stores nothing after its first prompt.
- A file is valid for one build of the server (the build tag), one chunk size, one n-gram table and MTP on or off.
- No checkpoint off the 512-token grid, none for a prompt shorter than 512 tokens, nothing at the end of an answer. Since
  dev88 `--idle-unload` is the exception: at an unload the end of the conversation and the end of the last prompt are
  stored wherever they are, and what is read after such a restore is not cut into a cold run's chunks
  ([REDLITE_DEV88_SERVICE.md](REDLITE_DEV88_SERVICE.md), B1).
- Not measured: 24 GiB Macs, depth 2 with `--state-dir` (the checkpoint is taken at prefill, before any draft), a store on
  a slow disk, the Qwen4 server under `redlite delegate`.
- The size is the float32 cache's; see above for the one reduction proposed.
