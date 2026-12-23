# dev87: a confidence gate on the first MTP draft

With `--mtp` every pass runs two trunk rows: the pending token and the block's draft of the next one. A plain step costs
less than such a pass, so a draft that is often thrown away costs speed. `--mtp-pmin1 P` (`redlite-qwen4 generate` and
`redlite-qwen4-server`) skips the pass when the block's own probability of its draft is below `P` and runs one plain step.

## Semantics

- `P` in [0, 1], default 0 (off). At 0 the probability is not computed and the loop is the one without the option.
- The probability is the softmax of the block's draft logits at the draft (the rows the draft head scored; with the
  prefix head this overestimates the full-head value).
- A gated pass is the existing single step of the loop (the one already used past the indexer's top-k or at the end of
  the context): the block's K/V at that position is already written by the draft step, the trunk runs the pending token,
  gives its residual to the next draft, and the token is sampled from its logits.
- With `--mtp-depth 2` a gated first draft also skips the second draft. `--mtp-pmin` is unchanged.
- Verification never depends on a draft, so the ids are those of a run without the gate.
- Statistics lines: `N single steps (M gated)`.
- `RL_QWEN4_MTP_TRACE=FILE` (both tools, depth 1 and 2): one line per pass, `p1 p2 rows kept ms`; a gated single step is
  `p1 0 1 1 ms`. `kept` counts the rows kept, `ms` is the wall time of the pass with its block steps.

## Calibration

`redlite-qwen4-server --mtp`, one run on 2026-12-23 17:54 to 17:57 CET with every draft verified, one with every pass gated
(`--mtp-pmin1 1`) for the time of a single step. Apple M4 Max 48 GiB, macOS 27.3.1. Cells: first drafts kept over passes,
by the block's probability `p1`.

| p1 | code | prose | code, thinking | italian | agent turn, 2 files read, thinking | rewrite a file with type hints | json extraction | logic puzzle, thinking | all |
|---|---|---|---|---|---|---|---|---|---|
| 0 to 0.2 | 0/0 | 0/3 (0 %) | 0/1 (0 %) | 0/8 (0 %) | 0/0 | 0/0 | 0/0 | 0/1 (0 %) | 0/13 (0 %) |
| 0.2 to 0.3 | 1/2 (50 %) | 0/5 (0 %) | 1/3 (33 %) | 5/25 (20 %) | 0/1 (0 %) | 0/0 | 0/0 | 0/2 (0 %) | 7/38 (18 %) |
| 0.3 to 0.4 | 2/4 (50 %) | 10/19 (53 %) | 1/6 (17 %) | 3/27 (11 %) | 0/0 | 0/0 | 0/0 | 6/12 (50 %) | 22/68 (32 %) |
| 0.4 to 0.5 | 2/5 (40 %) | 17/42 (40 %) | 9/18 (50 %) | 10/42 (24 %) | 0/0 | 0/0 | 0/0 | 6/13 (46 %) | 44/120 (37 %) |
| 0.5 to 0.6 | 4/11 (36 %) | 20/41 (49 %) | 10/18 (56 %) | 9/31 (29 %) | 0/0 | 2/2 (100 %) | 1/1 (100 %) | 10/20 (50 %) | 56/124 (45 %) |
| 0.6 to 0.7 | 3/11 (27 %) | 13/31 (42 %) | 14/22 (64 %) | 13/20 (65 %) | 1/1 (100 %) | 2/2 (100 %) | 0/0 | 13/18 (72 %) | 59/105 (56 %) |
| 0.7 to 0.8 | 6/7 (86 %) | 21/36 (58 %) | 13/18 (72 %) | 18/39 (46 %) | 0/0 | 0/0 | 0/0 | 10/16 (62 %) | 68/116 (59 %) |
| 0.8 to 0.9 | 21/23 (91 %) | 30/39 (77 %) | 22/25 (88 %) | 16/32 (50 %) | 0/0 | 1/2 (50 %) | 1/2 (50 %) | 18/20 (90 %) | 109/143 (76 %) |
| 0.9 to 0.95 | 8/9 (89 %) | 25/29 (86 %) | 17/19 (89 %) | 14/20 (70 %) | 0/0 | 1/1 (100 %) | 1/1 (100 %) | 20/20 (100 %) | 86/99 (87 %) |
| 0.95 to 1 | 240/241 (100 %) | 107/111 (96 %) | 190/193 (98 %) | 93/98 (95 %) | 13/13 (100 %) | 293/293 (100 %) | 80/80 (100 %) | 196/198 (99 %) | 1212/1227 (99 %) |

Median ms per pass in this run, block steps included: code: single 14.36, pass kept 23.35, pass thrown 21.04; prose: single 14.51, pass kept 25.05, pass thrown 24.80; code, thinking: single 14.56, pass kept 24.57, pass thrown 24.90; italian: single 15.32, pass kept 25.52, pass thrown 26.04; agent turn, 2 files read, thinking: single 15.76, pass kept 22.15, pass thrown 26.76; rewrite a file with type hints: single 14.47, pass kept 20.54, pass thrown 25.25; json extraction: single 14.77, pass kept 23.27, pass thrown 24.57; logic puzzle, thinking: single 14.56, pass kept 23.25, pass thrown 24.26. The GPU was slower here than in the A/B runs below
(its code request ran at 80 tok/s against 93), so these times are only used for the model, not claimed.

A model that replaces each gated pass by one token at the single step's time predicted these gains in percent (it did not
hold up, see the next section):

| threshold | code | prose | code, thinking | italian | agent turn, 2 files read, thinking | rewrite a file with type hints | json extraction | logic puzzle, thinking | geomean |
|---|---|---|---|---|---|---|---|---|---|
| 0.30 | -0.0 | +0.9 | +0.4 | +3.4 | +3.3 | +0.0 | +0.0 | +0.4 | +1.04 |
| 0.45 | -0.0 | +2.8 | +1.5 | +8.9 | +3.3 | +0.0 | +0.0 | +1.0 | +2.15 |
| 0.60 | +1.3 | +6.1 | +2.7 | +13.4 | +3.3 | -0.1 | -0.0 | +2.5 | +3.56 |
| 0.70 | +1.9 | +7.7 | +3.4 | +13.6 | +1.6 | -0.1 | -0.0 | +2.5 | +3.75 |
| 0.85 | +1.8 | +9.3 | +4.0 | +15.7 | +1.6 | -0.2 | -0.0 | +2.6 | +4.24 |
| 0.90 | +1.9 | +9.2 | +3.6 | +17.5 | +1.6 | +0.0 | +0.4 | +2.1 | +4.41 |

The times of the A/B runs put the break-even at a kept chance of about 0.5 (a single step with its block step about
14.4 ms for one token, a pass with its block step about 21.5 ms for one or two). The measured kept rate reaches that
around `p1` 0.6 over all requests, and higher on Italian.

## Measured

The same server binary, one server per cell, a discarded warm-up request, greedy, at most 600 tokens, three rounds with the
order reversed every other round, tok/s as the server's log line gives it. Apple M4 Max 48 GiB, macOS 27.3.1,
2026-12-23. Median first, the three runs in brackets; counts from round 0. All answers are identical across
configurations (tool call ids aside, which carry a timestamp).

Series 1, 17:58 to 18:09 CET:

| Request | tokens | off tok/s | g60 tok/s | g85 tok/s | g60 vs off | g85 vs off | off: passes / single (gated) / kept % | g60: passes / single (gated) / kept % | g85: passes / single (gated) / kept % |
|---|---|---|---|---|---|---|---|---|---|
| code | 600 | 93.4 (93.4 / 93.9 / 93.2) | 93.2 (93.2 / 92.9 / 93.8) | 92.5 (91.7 / 93.7 / 92.5) | -0.2 % | -1.0 % | 313 / 0 (0) / 91.7 | 295 / 25 (25) / 94.9 | 276 / 56 (56) / 97.1 |
| prose | 600 | 82.8 (84.4 / 82.6 / 82.8) | 82.0 (82.0 / 82.8 / 81.8) | 81.9 (81.9 / 81.8 / 82.1) | -1.0 % | -1.1 % | 356 / 0 (0) / 68.3 | 271 / 118 (118) / 77.5 | 194 / 229 (229) / 90.7 |
| code, thinking | 600 | 91.0 (92.2 / 90.3 / 91.0) | 90.5 (89.6 / 91.1 / 90.5) | 89.3 (89.2 / 89.3 / 89.6) | -0.5 % | -1.9 % | 323 / 0 (0) / 85.8 | 289 / 46 (46) / 91.7 | 247 / 112 (112) / 97.6 |
| italian | 522 | 72.6 (72.6 / 72.9 / 72.1) | 76.4 (76.4 / 76.4 / 77.0) | 74.9 (75.1 / 74.9 / 74.5) | +5.2 % | +3.2 % | 342 / 0 (0) / 52.9 | 224 / 134 (134) / 73.7 | 158 / 233 (233) / 83.5 |
| agent turn, 2 files read, thinking | 28 | 81.1 (81.7 / 81.1 / 80.8) | 81.7 (81.6 / 81.8 / 81.7) | 83.5 (86.6 / 83.5 / 83.1) | +0.7 % | +3.0 % | 15 / 0 (0) / 93.3 | 14 / 1 (1) / 100.0 | 13 / 2 (2) / 100.0 |
| rewrite a file with type hints | 600 | 97.6 (98.5 / 97.6 / 97.1) | 97.1 (96.1 / 97.4 / 97.1) | 95.9 (99.2 / 95.9 / 95.8) | -0.5 % | -1.7 % | 300 / 0 (0) / 99.7 | 299 / 3 (3) / 99.3 | 297 / 7 (7) / 99.3 |
| json extraction | 167 | 94.9 (94.7 / 94.9 / 94.9) | 95.3 (96.4 / 95.3 / 95.1) | 96.9 (97.2 / 94.8 / 96.9) | +0.4 % | +2.1 % | 84 / 0 (0) / 98.8 | 83 / 1 (1) / 100.0 | 83 / 1 (1) / 100.0 |
| logic puzzle, thinking | 600 | 91.5 (91.5 / 91.8 / 91.3) | 92.2 (91.3 / 92.2 / 92.2) | 89.3 (91.7 / 89.3 / 89.0) | +0.8 % | -2.4 % | 320 / 0 (0) / 87.2 | 281 / 52 (52) / 95.0 | 247 / 109 (109) / 98.8 |

Geometric mean over the eight requests: 0.6 +0.60 %, 0.85 -0.00 %.

Series 2, 18:10 to 18:22 CET:

| Request | tokens | off tok/s | g45 tok/s | g70 tok/s | g45 vs off | g70 vs off | off: passes / single (gated) / kept % | g45: passes / single (gated) / kept % | g70: passes / single (gated) / kept % |
|---|---|---|---|---|---|---|---|---|---|
| code | 600 | 93.5 (93.5 / 94.0 / 93.2) | 93.2 (93.1 / 93.2 / 93.2) | 93.4 (95.6 / 93.4 / 93.1) | -0.3 % | -0.1 % | 313 / 0 (0) / 91.7 | 309 / 7 (7) / 91.9 | 284 / 39 (39) / 97.5 |
| prose | 600 | 82.6 (82.5 / 82.6 / 83.0) | 83.2 (83.2 / 82.7 / 83.2) | 82.8 (82.5 / 83.3 / 82.8) | +0.7 % | +0.2 % | 356 / 0 (0) / 68.3 | 321 / 44 (44) / 72.9 | 242 / 155 (155) / 83.5 |
| code, thinking | 600 | 90.7 (91.0 / 90.7 / 90.5) | 91.2 (90.6 / 91.5 / 91.2) | 90.4 (90.4 / 90.3 / 90.6) | +0.6 % | -0.3 % | 323 / 0 (0) / 85.8 | 308 / 16 (16) / 89.6 | 273 / 71 (71) / 93.8 |
| italian | 522 | 72.6 (72.6 / 72.4 / 72.7) | 74.3 (74.2 / 74.8 / 74.3) | 75.6 (75.9 / 75.6 / 75.4) | +2.3 % | +4.1 % | 342 / 0 (0) / 52.9 | 266 / 85 (85) / 64.7 | 205 / 165 (165) / 74.6 |
| agent turn, 2 files read, thinking | 28 | 82.2 (82.2 / 84.1 / 80.7) | 82.5 (82.6 / 82.5 / 80.9) | 83.3 (83.0 / 83.7 / 83.3) | +0.4 % | +1.3 % | 15 / 0 (0) / 93.3 | 14 / 1 (1) / 100.0 | 13 / 2 (2) / 100.0 |
| rewrite a file with type hints | 600 | 97.5 (97.5 / 96.9 / 98.0) | 96.8 (96.5 / 98.2 / 96.8) | 96.7 (96.7 / 96.2 / 97.0) | -0.7 % | -0.8 % | 300 / 0 (0) / 99.7 | 300 / 0 (0) / 99.7 | 298 / 5 (5) / 99.3 |
| json extraction | 167 | 95.4 (95.4 / 96.2 / 95.0) | 95.0 (94.7 / 95.0 / 96.0) | 95.0 (95.8 / 94.7 / 95.0) | -0.4 % | -0.4 % | 84 / 0 (0) / 98.8 | 84 / 0 (0) / 98.8 | 83 / 1 (1) / 100.0 |
| logic puzzle, thinking | 600 | 91.1 (92.0 / 91.0 / 91.1) | 91.0 (91.0 / 91.7 / 90.4) | 91.3 (91.3 / 91.1 / 91.7) | -0.1 % | +0.2 % | 320 / 0 (0) / 87.2 | 301 / 26 (26) / 90.4 | 270 / 70 (70) / 96.3 |

Geometric mean over the eight requests: 0.45 +0.30 %, 0.7 +0.52 %.

### Reading and default

- The gate works as a filter: on Italian at 0.7 the kept rate goes from 52.9 % to 74.6 % and 165 passes become single
  steps. The speed gain is much smaller than the model said: Italian +4.1 % (0.7) and +5.2 % (0.6), prose -1.1 % to
  +0.7 % at every threshold tried, code -1.0 % to -0.1 %.
- 0.7 is the best measured value: the highest gain that leaves code (-0.1 %) and prose (+0.2 %) where they were.
- The default stays 0 (off): one request of eight gains, and the others move by -0.8 to +1.3 % at 0.7, which is the
  size of the run-to-run spread and does not show that the gate never loses. `--mtp-pmin1 0.7` is the opt-in value.
- The server's launcher does not pass the option.

## Checks

Same machine, 2026-12-23 18:23 to 18:29 CET, on the code of this change.

- `redlite-qwen4 generate` on the real model, one Italian chat prompt, 200 tokens: the same text without `--mtp`, with
  `--mtp`, with `--mtp-pmin1 0.7` at depth 1 (42 gated) and depth 2 (38 gated), and with `--mtp-pmin1 1` (159 gated).
- `redlite-qwen4-metal-test`: OK.
- `scripts/dev/qwen4_server_check.py` with `--mtp` and with `--mtp --mtp-depth 2`: YES (gate off, the default).
- `tests/test_native_server*.py` (68 tests) and `tests/test_qwen4*.py` (17 tests): OK.
- `scripts/dev/local_ci.sh`: PASS. The CLI's offline test has a new case: every draft gated gives the same ids, no pass
  and a non-zero gated count.

## Scope boundary

One machine (Apple M4 Max 48 GiB, macOS 27.3.1), one model file (ISTA-DASLab IQ3_S, n-gram table from UD-Q4_K_XL), full
expert residency (cache 18432 MiB), greedy only, the eight requests of `scripts/dev/qwen4_mtp_depth_bench.py` at 600
tokens at most, depth 1 for the speed numbers. Sampled answers, depth 2 speed with the gate, contexts past 2048 and
other builds were not measured. Nothing is claimed for a 24 GiB Mac or another chip.
