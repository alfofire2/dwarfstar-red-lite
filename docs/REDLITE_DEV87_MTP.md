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

## Exactness

The generated text is byte-identical between A, B and a run without `--mtp`, for both prompts at both depths (all 24 runs
against two plain runs). `qwen4_metal_check.sh` (cache 18432): every line OK, including verify depth 1 and 2 and the
`--mtp` / `--mtp --mtp-depth 2` chat answers. `qwen4_server_check.py --mtp` and `--mtp --mtp-depth 2`: `QWEN4 SERVER CHECK: YES`.
Model-free: `redlite-qwen4-metal-test` checks a draft over half the synthetic vocabulary (its logits are the full head's,
the rest `-inf`, one-shot).

## Scope boundary

One model file (ISTA IQ3_S), two prompts, 400 tokens, short contexts, one machine. The fallback path was never taken in
these runs (English and code stay under id 98304), so its cost and effect are not measured; a high-id text (CJK, say)
was not tried. `--mtp-pmin` reads the block's probability of its draft: with a prefix head the softmax runs over fewer
rows, so that probability is an overestimate; the gate is unchanged. While the prefix is used a draft can never be a
high-id token, so such a token is always a rejected draft (the trunk still produces it).
