# dev87: the MTP draft scores a prefix of the output head

The MTP block drafts a token with the full output head (248,320 rows). Verification never depends on the draft: the trunk
checks it in a multi-row pass with the full head, so a wrong or different draft only costs speed. The draft can therefore
read fewer rows. The idea comes from antirez/ds4 (its Qwen4 draft prefix); the code here is written from the rule alone.

## What changed

- `rl_qwen4_draft_rows(ids, n, vocab, special)` (`native/redlite_native_qwen4.c`), one shared helper for
  `redlite-qwen4 generate --metal --mtp` (depth 1, depth 2, `--mtp-measure`) and `redlite-qwen4-server`. `ids` end with
  the token being fed; it and the 31 before it (prompt tokens count) are looked at. An id >= 98304 is a miss, except
  `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`. Two misses: the full head (returns 0); otherwise 98304 rows.
  Decided again for every draft, no hysteresis. For the second draft of depth 2 the fed token is the first draft.
- `rl_qwen4_metal_mtp_rows(m, rows)`: a one-shot setting for the next `rl_qwen4_metal_mtp_step`. The head product runs on a
  copy of the `output` weight descriptor with `rows = N` (every row kernel reads the row count from the descriptor, and
  the rows of a quantized matrix are contiguous, so a prefix is the first N rows of the same buffer). Only N logits are
  copied back; the rest of the caller's array is set to `-inf`. The trunk's head, every verify row, `metal-parity ... --mtp`,
  `--verify` and `parity --mtp-ref` never set it, so they keep comparing the full head.
- `RL_QWEN4_MTP_DRAFT_ROWS` (read once): unset = the rule, `0` = always the full head (the A/B baseline), N = always N
  rows (clamped to the vocabulary).
- The MTP stats line gains "MTP draft head: the full head in X of Y drafts" (also in the server log).

## Measured

The number to keep is the first table: +2.7 % at depth 1 with the machine at its usual speed. The second table was
measured on a day when the GPU ran at about half speed, which made the block's saving a larger share of the token.

### In the machine's usual state (macOS 27.3.1, 2026-12-22 evening)

Apple M4 Max 48 GiB, macOS 27.3.1 (26C91, installed that afternoon), 100 W, same model, command and prompts, 400 tokens,
three alternated rounds of A (`RL_QWEN4_MTP_DRAFT_ROWS=0`, depth 1), B (default, depth 1) and C (default,
`--mtp-depth 2`, `--mtp-pmin` 0.9), 30 s apart. Plain decode before the runs: 70.7 tok/s.

| Prompt | A full head | B prefix head | C prefix head, depth 2 | B over A | C over A | C over B | MTP block ms/step A / B / C |
|---|---|---|---|---|---|---|---|
| code | 82.69 / 82.64 / 82.71 | 86.81 / 84.90 / 84.37 | 85.99 / 86.68 / 87.16 | +2.7 % | +4.8 % | +2.1 % | 1.27 / 0.95 / 1.00 |
| prose | 62.79 / 75.22 / 75.43 | 77.35 / 77.27 / 77.28 | 77.42 / 77.53 / 77.36 | +2.7 % | +2.9 % | +0.2 % | 1.33 / 0.97 / 1.02 |

Percentages are over the medians (the first prose run of A, 62.79, is an outlier below its two others). All nine texts
of each prompt are identical. The fallback to the full head was taken in 0 drafts. With the cheaper draft, depth 2 with
`--mtp-pmin` alone is ahead of depth 1 on code and level with it on prose in these runs (in dev86, with the full head, it
lost on prose); two prompts are not enough to change the default, which stays depth 1. After the update the checks
were run again: `qwen4_metal_check.sh --long` at 18432 MiB (every line OK, the 2545-id prompt and the depth-2 verify
over it included), `qwen4_server_check.py --mtp` YES, `scripts/dev/local_ci.sh` PASS.

### On the slow day (macOS 27.0.1, 2026-12-22 morning)

Apple M4 Max 48 GiB, macOS 27.0.1, 2026-12-22, ISTA IQ3_S, `generate ... --chat --metal --mtp [--mtp-depth 2] --max-tokens 400
--cache-mib 18432`, the two prompts of `scripts/dev/qwen4_bench.py`, A (`RL_QWEN4_MTP_DRAFT_ROWS=0`) and B (default) alternated
three times, 40 s apart. Record: `benchmarks/m4max-dev87-qwen4-mtp-draft-head.json`.

| Case | A full head, median tok/s | B prefix head, median tok/s | Gain | First draft kept | Full-head drafts in B | MTP block ms/step A -> B |
|---|---|---|---|---|---|---|
| depth 1, code | 44.13 | 46.32 | +5.0 % | 88.7 % | 0 of 212 | 2.15 -> 1.59 |
| depth 1, prose | 40.22 | 42.56 | +5.8 % | 70.9 % | 0 of 234 | 2.22 -> 1.59 |
| depth 2, code | 44.03 | 47.49 | +7.9 % | 83.9 % | 0 of 288 | 2.31 -> 1.61 |
| depth 2, prose | 40.13 | 43.00 | +7.2 % | 70.2 % | 0 of 303 | 2.42 -> 1.64 |

The draft acceptance is the same in A and B on these prompts. Plain decode (no `--mtp`) on the same binary: 38.6 (code),
37.7 (prose) tok/s. The absolute numbers are about half of the dev86 record on the same machine (84 / 72 tok/s then),
so only the A/B ratio is claimed. It is the machine's state that day, not the code: the released 0.10.1 binary gave the
same 38.1 tok/s on the code prompt, and the same command swung between runs (72.5 tok/s with 13.2 ms of GPU time per
token once, 35 to 41 tok/s with 24.2 ms otherwise) with no thermal warning, 100 W on the charger, no swap pressure and
no other GPU job (29 days of uptime). The block's own time per step (the last column) moved the same way in all four
cases.

## Depth 2 on eight kinds of request (2026-12-23): not the default yet

The two prompts above were not enough to choose a default, so depth 1 and depth 2 (`--mtp-pmin` 0.9) were compared in the
server on eight requests: `python3 scripts/dev/qwen4_mtp_depth_bench.py MODEL --ple TABLE --out DIR`. Apple M4 Max
48 GiB, macOS 27.3.1, 100 W, ISTA IQ3_S, `redlite-qwen4-server --cache-mib 18432 --context 32768 --mtp [--mtp-depth 2]`
at main 23ffb92, temperature 0, 400 tokens at most. One server per run answers the eight requests and stops; a
discarded warm-up server, then the depths alternate (1 2, 2 1, 1 2), 30 s apart. Decode tok/s from the server's log
line; the percentage is over the medians.

| Request | Prompt tokens | Generated | Depth 1 tok/s | Depth 2 tok/s | Depth 2 over 1 | Depth 1 counters | Depth 2 counters |
|---|---|---|---|---|---|---|---|
| code | 54 | 400 | 81.70 / 83.40 / 81.90 | 82.20 / 83.60 / 84.20 | +2.1 % | 212 two-token passes, draft kept in 188 (88.7 %), 0 single steps | 168 passes (92 of three tokens), first draft kept in 141 (83.9 %), second in 90, 0 single steps |
| prose | 57 | 400 | 74.40 / 78.80 / 74.40 | 74.90 / 74.30 / 74.90 | +0.7 % | 234 two-token passes, draft kept in 166 (70.9 %), 0 single steps | 215 passes (42 of three tokens), first draft kept in 151 (70.2 %), second in 34, 0 single steps |
| code, thinking | 54 | 400 | 75.10 / 76.10 / 75.90 | 74.70 / 75.40 / 76.00 | -0.7 % | 230 two-token passes, draft kept in 169 (73.5 %), 0 single steps | 206 passes (52 of three tokens), first draft kept in 148 (71.8 %), second in 45, 0 single steps |
| italian | 53 | 400 | 65.50 / 64.90 / 65.40 | 62.60 / 62.70 / 63.00 | -4.1 % | 261 two-token passes, draft kept in 139 (53.3 %), 0 single steps | 251 passes (22 of three tokens), first draft kept in 131 (52.2 %), second in 18, 0 single steps |
| agent turn, 2 files read, thinking | 11329 | 28 | 73.70 / 71.90 / 72.50 | 71.30 / 78.20 / 76.10 | +5.0 % | 15 two-token passes, draft kept in 14 (93.3 %), 0 single steps | 12 passes (7 of three tokens), first draft kept in 10 (83.3 %), second in 7, 0 single steps |
| rewrite a file with type hints | 831 | 400 | 86.50 / 86.20 / 87.20 | 91.00 / 91.50 / 90.20 | +5.2 % | 200 two-token passes, draft kept in 200 (100.0 %), 0 single steps | 137 passes (129 of three tokens), first draft kept in 135 (98.5 %), second in 128, 0 single steps |
| json extraction | 164 | 167 | 83.70 / 84.10 / 84.70 | 88.60 / 88.80 / 88.90 | +5.6 % | 84 two-token passes, draft kept in 83 (98.8 %), 0 single steps | 58 passes (52 of three tokens), first draft kept in 57 (98.3 %), second in 52, 0 single steps |
| logic puzzle, thinking | 84 | 400 | 80.80 / 80.90 / 81.10 | 82.40 / 83.10 / 83.30 | +2.7 % | 214 two-token passes, draft kept in 185 (86.4 %), 0 single steps | 171 passes (87 of three tokens), first draft kept in 144 (84.2 %), second in 84, 0 single steps |

Geometric mean of depth 2 over depth 1: +2.0 %.

- Where drafts are easy (rewriting a file, JSON, code, the logic puzzle) depth 2 gains 2 to 6 %.
- Italian prose loses 4.1 % although only 22 of 251 passes ran a third row. So a depth-2 pass costs about 0.6 ms more
  than a depth-1 pass before the gate decides anything (the first draft's probability, read on the CPU from the draft
  head's logits); that fixed cost, not the rejected third rows, is what loses here.
- The agent turn generated 28 tokens (one tool call): its +5.0 % is noise-sized. A second run of that request alone
  gave 73.7 against 71.9 tok/s (-2.4 %).
- Answers: text, reasoning and tool calls were the same in every run. The first script also compared tool-call ids,
  which carry the request's time, and so reported the agent turn in every run, depth 1 included; the script now ignores
  the ids, and the second run of that request (both depths) reported 0 differing answers.
- A Python test run of another job overlapped the last rounds; no other GPU job ran.

**Decision.** Depth 1 stays the default: the mean sits at the project's 2 % bar and one kind of request loses 4 %.
The open item is the gate's fixed cost per pass; with that removed depth 2 would be level or ahead on every request
measured here. Record: `benchmarks/m4max-dev87-qwen4-mtp-depth2-requests.json`.

## Exactness

The generated text is byte-identical between A, B and a run without `--mtp`, for both prompts at both depths (all 24 runs
against two plain runs). `qwen4_metal_check.sh` (cache 18432): every line OK, including verify depth 1 and 2 and the
`--mtp` / `--mtp --mtp-depth 2` chat answers. `qwen4_server_check.py --mtp` and `--mtp --mtp-depth 2`: `QWEN4 SERVER CHECK: YES`.
Model-free: `redlite-qwen4-metal-test` checks a draft over half the synthetic vocabulary (its logits are the full head's,
the rest `-inf`, one-shot).

## Tried and removed: the second draft gated on acceptance history

At depth 2 the second draft was attempted whenever the block's own probability of the first draft was `--mtp-pmin` or more
(0.9). A rejected second draft costs a second block step and a third trunk row, which is why depth 2 gained little on code
and lost on prose in dev86. antirez/ds4 gates it on history instead. The rule was reimplemented, measured, found to add
nothing over `--mtp-pmin` alone, and taken out again (`docs/WHAT_DID_NOT_WORK.md`). The policy that was tried, in
`redlite-qwen4 generate` and the server:

- closed at the start of every answer (the server resets it per request);
- opens when the last 8 passes all kept their first draft;
- closes when fewer than 6 of the last 8 did;
- closes after 2 passes in a row with the first draft kept and the second rejected, and clears the window: 8 fresh kept
  first drafts to open again (upstream makes this exit permanent for the answer; here it is not);
- the second draft is attempted when the gate is open AND the `--mtp-pmin` test passes, so `--mtp-pmin 0` is history alone.

In the measurement `RL_QWEN4_MTP_HIST=0` switched the gate off (pmin alone, which is what the tree has again). The
default depth stays 1.

### Measured

Apple M4 Max 48 GiB, macOS 27.0.1, 2026-12-22, ISTA IQ3_S, `--chat --metal --batch 512 --cache-mib 18432 --threads 12
--max-tokens 400`, the two prompts of `scripts/dev/qwen4_bench.py`, V1 to V4 alternated in three rounds, 40 s apart.
Record: `benchmarks/m4max-dev87-qwen4-mtp-depth2-gate.json`. **Machine state: mixed.** Plain decode, code prompt, 120 tokens,
twice before the runs: 67.4 and 31.6 tok/s (a fast and a slow state 40 s apart); the variants ran at about 45 tok/s at
depth 1, so mostly the slow state. Only ratios are claimed.

| Prompt | Variant | Median tok/s (min to max) | vs V1 | Tokens per pass | Three-row passes | Second drafts tried / kept | Gate open |
|---|---|---|---|---|---|---|---|
| code | V1 depth 1 | 45.53 (41.88 to 46.47) | | 1.887 | | | |
| code | V2 pmin alone | 47.74 (47.28 to 49.97) | +4.9 % | 2.375 | 92 of 168 | 92 / 90 | always |
| code | V3 history and pmin | 47.52 (47.35 to 49.57) | +4.4 % | 2.306 | 82 of 173 | 82 / 80 | 128 of 173 |
| code | V4 history alone | 47.13 (45.92 to 47.27) | +3.5 % | 2.367 | 106 of 169 | 106 / 85 | 106 of 169 |
| prose | V1 depth 1 | 42.45 (39.27 to 43.21) | | 1.709 | | | |
| prose | V2 pmin alone | 42.51 (41.36 to 44.75) | +0.1 % | 1.860 | 42 of 215 | 42 / 34 | always |
| prose | V3 history and pmin | 42.56 (41.60 to 43.82) | +0.3 % | 1.747 | 11 of 229 | 11 / 10 | 64 of 229 |
| prose | V4 history alone | 41.21 (31.07 to 41.64) | -2.9 % | 1.778 | 48 of 225 | 48 / 18 | 48 of 225 |

All 12 generated texts of each prompt are byte-identical across variants and rounds.

Reading: the result is negative. On code the best variant is V2 (pmin alone), V3 and V4 are within the run-to-run spread
(1 to 3 tok/s) of it, so the history gate adds nothing there. On prose V1, V2 and V3 are the same within the spread
(about 4 tok/s over three runs); V4 is lowest, its median -2.9 % with one slow outlier (31.07, a slow-state run) in the
three. So a depth-2 variant is at least as fast as depth 1 on prose, but pmin 0.9 alone already was (V2): in this
build the second draft no longer loses on prose, and the history gate only trims three-row passes (4.8 % of passes in V3
against 19.5 % in V2) without a measurable gain. The draft-head prefix made the block step cheaper (1.6 ms), which
is probably why the wasted second step no longer costs much. One model, two prompts, one machine in a mixed GPU state.

## Scope boundary

One model file (ISTA IQ3_S), two prompts, 400 tokens, short contexts, one machine. The fallback path was never taken in
these runs (English and code stay under id 98304), so its cost and effect are not measured; a high-id text (CJK, say)
was not tried. `--mtp-pmin` reads the block's probability of its draft: with a prefix head the softmax runs over fewer
rows, so that probability is an overestimate; the gate is unchanged. While the prefix is used a draft can never be a
high-id token, so such a token is always a rejected draft (the trunk still produces it).

The history gate was measured on the same two prompts, 400 tokens, three rounds, in a mixed GPU state (plain decode 67.4
and 31.6 tok/s before the runs); no gain over `--mtp-pmin` alone was found, so the gate was removed and depth 1 stays the default. What the same
runs suggest, and what is left to check in the fast GPU state: with the cheaper draft, depth 2 with `--mtp-pmin` alone
was +4.9 % on code and level on prose, so it is a candidate default. Not tried: other prompts (chat, long code), window or thresholds other than 8, 6 and 2, a run in the
fast GPU state.
