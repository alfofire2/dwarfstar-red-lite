# dev88 track C: The Qwen4 state grows with the context in use

> **For the implementer:** read sections 4 and 5 of [REDLITE_DEV88_PLAN.md](REDLITE_DEV88_PLAN.md) first, then this
> page up to "C0" (its "Commands of this track" holds the setup every package uses), then only your work package. Do C0,
> C1, C2 in order on the branch `dev88/state-growth`; C3 comes later, on `dev88/context-default`, when C2, A8 and B2 are
> on `main`. Line numbers are those of commit `ee851cb`; search for the quoted string, because earlier packages move the
> lines.

**Goal:** `redlite-qwen4-server` takes memory for the positions a conversation uses, not for the whole context, with
bit-identical outputs.

**Architecture:** the Metal state of Qwen4 has four buffers that grow with the position, for each of the ten attention
layers and for the MTP block: K rows, V rows, the indexer's raw keys and its pooled blocks. Today
`rl_qwen4_metal_open` sizes them for the whole context, and all of it becomes resident at the first prompt: at context
131072 a 21,579-token prompt peaks at the same 26.15 GiB as a 128,421-token one (`docs/REDLITE_DEV87_CONTEXT.md`,
"Memory"). This track gives the state a capacity in positions. When a pass, a restored checkpoint or a request needs
more, `q4m_grow` replaces the buffers one at a time by longer ones. Kernels, offsets, state files and the refusal of a
full context do not change.

An earlier, unpublished dev87 plan advised against growing. What became of its three objections:

| Objection | Now |
| --- | --- |
| "A grow holds the old and the new state together" | True for one buffer at a time only: 256 MiB at 131072, 512 MiB at 262144 |
| "The end size is the same" | True. The gain is only for conversations that do not fill the context |
| "It moves an out-of-memory into the middle of a conversation" | **Stands.** The default context stays one measured to fit when full; C3 grows once, before the request starts, and answers a clean 400 when there is no memory; an answer that finds none later ends with `length` and keeps the conversation |

Sizes used below, from the code: 52,096 bytes per position over the 11 layers with float32 K/V, 29,568 with
`--kv f16`. 16384 positions are 0.795 GiB (float32), 131072 are 6.36 GiB.

## Files

| File | Package | Responsibility |
| --- | --- | --- |
| `scripts/dev/metal_buffer_probe.m` | C0, create | what a shared Metal buffer costs: footprint, copy times, release, default math mode |
| `scripts/dev/qwen4_ctx_mem.py` | C0, create | the memory runner: one server, one needle prompt, a second turn, footprint sampled twice a second and the kernel's lifetime maximum, a guard |
| `native/redmetal_qwen4.m` | C1, C2, C3 | the Metal state: the four fixes, `q4m_grow`, `rl_qwen4_metal_reserve`, the memory budget |
| `native/redlite_native_qwen4.h` | C1, C2 | new fields of `rl_qwen4_metal_stats`, the declaration of `rl_qwen4_metal_reserve` |
| `native/redlite_native_qwen4_metal_test.c` | C1, C2, C3 | model-free tests: `mtp_check`, `long_check`, new `sizes_check`, `grow_check` and `grow_fail_check` |
| `scripts/build_qwen4_metal.sh` | C2 | a third run of that test, with an 8-position step |
| `scripts/dev/qwen4_metal_check.sh` | C2 | counts the grows of a run made with `RL_QWEN4_GROW` |
| `scripts/dev/qwen4_server_check.py` | C2, C3 | the same count; the `--reserve` check |
| `native/redlite_native_qwen4_server_cli.c` | C3 | reserve before a generation, 400 when the prompt has no room; reserve before a decode pass, `length` when it has none |
| `redlite/cli.py`, `tests/test_qwen4.py` | C3 | the line that says what the state costs now and when full |
| `docs/REDLITE_DEV88_MEMORY.md` | C0 creates, each package adds | the result page |

No new C file, so no build script changes its source list.

## Track constraints

- Outputs are bit-identical to `RL_QWEN4_GROW=0`: logits, greedy ids, saved state bytes. One different byte is a stop.
- `RL_QWEN4_GROW=N`: the step in positions, read once in `rl_qwen4_metal_open`. Unset = 16384. 0 = the whole context at
  open, exactly today's behaviour.
- `RL_QWEN4_GROW_LOG=1`: one line on stderr per grow. Three test hooks: `RL_QWEN4_GROW_MAX=N`, a grow to more than N
  positions fails before it changes anything; `RL_QWEN4_GROW_FAIL=K`, the K-th buffer a grow allocates (counted from 1)
  comes back nil, so it fails half-way; `RL_QWEN4_GROW_BUDGET_MIB=N` (C3), the memory budget in MiB. All are read when a
  grow happens, never per token.
- The capacity never shrinks while the model is loaded. B1's unload is what gives memory back.
- `info.context` stays the limit the user asked for. It is never lowered to implement growth: `rl_qwen4_metal_to_cpu`
  and the CPU reference use it as their stride.
- The state file format does not change. A file of one K/V precision stays refused by the other (`precision_check`).
- The spare rows of today's formulas stay: 32 rows on K and V, 33 on the pooled blocks. Kernels read them.
- New stats fields are appended at the end of `rl_qwen4_metal_stats`. No signature in `native/redmetal_topk.m` changes.
- `scratch_tokens` does not change meaning: it is the row stride of `sel_dev`.

## Commands of this track

Run everything from the root of the worktree. Once per worktree, before any package:

```bash
mkdir -p "$DEV88_OUT"/C0 "$DEV88_OUT"/C1 "$DEV88_OUT"/C2 "$DEV88_OUT"/C3 "$DEV88_OUT/needle-src"
git archive 23ffb92 native redlite scripts/dev | tar -x -C "$DEV88_OUT/needle-src"
NEEDLE="$DEV88_OUT/needle-src/scripts/dev/needle_check.py"     # set it again in every new shell
```

The needle prompt is made of the C sources next to the needle script, so its length depends on the commit. With those of
`23ffb92`, as in `docs/REDLITE_DEV87_CONTEXT.md`, `--tokens 20000` gives 21,579 tokens, `--tokens 118000` 128,421 and
`--tokens 174000` 193,864.

| What | Command |
| --- | --- |
| **Build the server**; also the compile check of `redmetal_qwen4.m`. CPU only | `bash scripts/build_qwen4_server.sh` prints `Built .../redlite-qwen4-server` and no `warning:` |
| **The fast loop.** Needs the lock | `$GPU bash scripts/build_qwen4_metal.sh > "$DEV88_OUT/C1/metal.log" 2>&1` (the directory of your package) builds the model-free test and runs it; passed when the last line is `Built .../redlite-qwen4-metal-test` |
| Build the command-line tool. Needs the lock | `$GPU bash scripts/build_qwen4.sh` (its `selftest` generates on Metal) |
| One Python test file, CPU only | `PYTHONPATH=. python3 -m unittest tests.test_qwen4 -v` |
| Python fatal errors, CPU only | `ruff check redlite tests --select E9,F63,F7,F82` |
| Whole model-free gate. Needs the lock | `$GPU scripts/dev/local_ci.sh` must print `LOCAL CI: PASS` |

**The fast loop does not rebuild the server or the command-line tool.** `qwen4_ctx_mem.py` and `qwen4_server_check.py` run
`.deps/redmetal/redlite-qwen4-server`: build it after the last change to `native/` and before every run of theirs, or
they measure the old code and report a false result.

**The baseline command.** Every memory run on this page is this one, with the `--tag`, `--out` and further options named
where it is used (of an option given twice, the last counts):

```bash
$GPU python3 scripts/dev/qwen4_ctx_mem.py --model "$MODEL" --ple "$PLE" --needle "$NEEDLE" --context 131072 \
  --tokens 20000 --tag base --out "$DEV88_OUT/C0"
```

**The three real-model checks.** Section 4 of the master page means these. They need the lock, both tools built in the
worktree, and no other work on the Mac. The first takes more than an hour (three runs of about 20 minutes on the CPU
reference).

```bash
# 1. decode, prefill, verify and greedy text against the CPU reference
REDLITE_QWEN4_PLE="$PLE" REDLITE_QWEN4_CACHE_MIB=18432 $GPU scripts/dev/qwen4_metal_check.sh "$MODEL" --long
# 2. the server: text, reuse, rewind, tool round trip, SIGINT
$GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --mtp --mtp-depth 2
# 3. the server's state files
$GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --state --mtp
```

Passed: 1 exits 0 and every `qwen4.` line says `OK`; 2 ends with `QWEN4 SERVER CHECK: YES (--mtp --mtp-depth 2)`;
3 ends with `QWEN4 STATE CHECK: YES (--mtp --mtp-depth 1)`. C2 runs them with `RL_QWEN4_GROW` set (see there);
other tracks run them as written.

## Review focus

| What bites a user | Pinned by |
| --- | --- |
| The state grows while K/V steps of the MTP block are still running: rows are lost, drafts get worse and nothing says so | `grow_check`, the reserve with two steps in flight, then the drafts at 14 to 16 (C2) |
| A stored conversation longer than the capacity is restored after a restart | `grow_check`, second session: 22 positions loaded at capacity 8, one more grow, then the drafts at 22 and 23 (C2) |
| An edited message rewinds past a grow, or a rejected draft straddles one | `grow_check`, the mark at 12, the verify passes at 23 and 31 (C2) |
| A context that is not a multiple of the step, used to its last position | `grow_check`, context 45 with step 8, refusal of position 46 (C2) |
| Memory runs out in the middle of a conversation, or of an answer | `grow_fail_check` (C2) for the state, a grow that fails half-way included; `qwen4_server_check.py --reserve`, requests 2 to 5 (C3), for what the client gets |

---

## C0: Probe: what a Metal buffer costs; the memory runner in the repository

**Outcome:** the assumptions C2 rests on are measured on this macOS, and anyone with the model can repeat the
memory table of the documentation.

**Files**

- Create `scripts/dev/metal_buffer_probe.m`.
- Create `scripts/dev/qwen4_ctx_mem.py`, from `$REDLITE_MAIN/.deps/dev87/context/ctx_run.py`.
- Create `docs/REDLITE_DEV88_MEMORY.md`.
- Test: `python3 scripts/dev/qwen4_ctx_mem.py --selftest` (CPU only, no model).

**Interfaces**

- Consumes: `build_prompt(tokens)` and `NEEDLES` of `scripts/dev/needle_check.py`.
- Produces: the probe's `name=value` lines and the runner's command line and JSON, both used by C1, C2 and C3.

```
python3 scripts/dev/qwen4_ctx_mem.py --model MODEL --ple TABLE --context N --tokens N --tag NAME --out DIR
    [--bin FILE] [--needle FILE] [--no-mtp] [--cache-mib N] [--batch N] [--reps N]
    [--limit-gib 31.0] [--port 8177] [--env K=V]... [--server-arg=ARG]...
python3 scripts/dev/qwen4_ctx_mem.py --selftest
```

**Decisions**

- The probe is one file, built by the command in its first comment, no script:
  `xcrun --sdk macosx clang -O2 -fobjc-arc -Wall -Wextra -framework Foundation -framework Metal scripts/dev/metal_buffer_probe.m -o "$DEV88_OUT/C0/metal_buffer_probe"`.
- It takes one optional argument, the buffer size in MiB (default 1024), and prints exactly these lines in this order.
  Every `_mib` value is the process footprint minus the footprint before the first allocation; the footprint is
  `ri_phys_footprint` of `proc_pid_rusage(getpid(), RUSAGE_INFO_V4, ...)`.

```
device=...            name of MTLCreateSystemDefaultDevice()
os=...                NSProcessInfo.operatingSystemVersionString
size_mib=1024
math_mode=N           [MTLCompileOptions new].mathMode: 0 safe, 1 relaxed, 2 fast
recommended_gib=N.N   device.recommendedMaxWorkingSetSize
alloc_mib=N           after newBufferWithLength of buffer A, shared storage, untouched
gpu16k_mib=N          after a compute kernel wrote the first 16 KiB of A (command buffer completed)
gpu_all_mib=N         after the same kernel wrote all of A
memcpy_fresh_ms=N.N   memcpy(B.contents, A.contents, size), B new and untouched
memcpy_fresh_mib=N
memcpy_again_ms=N.N   the same copy again
blit_fresh_ms=N.N     a blit from A to C, C new and untouched, commit to completed
blit_fresh_mib=N
blit_again_ms=N.N
release_now_mib=N     all three buffers released
release_100ms_mib=N
release_1s_mib=N
```

- Each stage runs in its own `@autoreleasepool`, or the release lines measure the pool.
- **Rule 1, memcpy or blit in C2:** memcpy, unless the median `blit_fresh_ms` is less than half of the median
  `memcpy_fresh_ms` over three runs of the probe.
- **Rule 2, is a bound buffer resident as a whole:** yes when `gpu16k_mib` is at least 900. If it is lower, stop after
  C1 and report: a growing state would then save less than this page computes.
- **Rule 3, is a released buffer given back at once:** "small" means at most 5 % of the three buffers (154 MiB of 3072),
  by the median of the three runs. `release_now_mib` small: **at once**. Otherwise, `release_100ms_mib` or
  `release_1s_mib` small: **late**; C2 then reports the transient of a grow (`max_footprint_gib` less
  `requests[0].footprint_gib`) and C3's budget counts the old buffers as still held. None of the three small: stop after C1 and report,
  because a grow would hold the old and the new state together.
- What moves into `qwen4_ctx_mem.py` is the whole private runner: the `rusage`, `swap_mib` and `vm` readers, the watcher
  thread with its two limits (footprint above `--limit-gib`, swap grown by more than 1 GiB: the server is killed and
  `killed` says why), the needle request of 64 tokens and the second turn of 300. What changes:
  1. the five fixed paths become `--model`, `--ple`, `--out`, `--bin` (default `.deps/redmetal/redlite-qwen4-server` of
     the checkout) and `--needle` (default `scripts/dev/needle_check.py` of the checkout);
  2. the positional arguments become `--tag`, `--context`, `--tokens`; `--cache` becomes `--cache-mib`;
  3. `--server-arg=ARG`, repeatable, appended to the server's command line as is;
  4. `answer` and `turn2_text` are stored whole, not cut at 200 and 300 characters;
  5. `cmd` in the JSON holds the base name of every argument that contains a `/`, so a record can be published;
  6. the C sources the needles sit in belong to the checkout of `--needle`: say so in the module's docstring;
  7. a new key `max_footprint_gib`: the kernel's own maximum over the life of the server, the `max_footprint` value
     `rusage()` already reads (`ri_lifetime_max_phys_footprint`) and the runner never reported. The watcher keeps the last
     value it saw, and it is read once more right before the server is stopped. `peak_footprint_gib` stays what it was,
     the largest of samples 0.5 s apart: it is there for comparison with dev87 and can miss a short overlap of old and
     new buffers. Limits on this page are judged on `max_footprint_gib`.
- Output in `--out`: `TAG.json`, `TAG.server.log`, `TAG.footprint_idle.txt`, `TAG.footprint_after.txt`. The JSON keys keep
  their names: `tag cmd env swap_before_mib vm_before requests idle_footprint_gib idle_resident_gib vm_idle vm_after
  peak_footprint_gib peak_wired_gib killed swap_after_mib vm_closed exit`, plus the new `max_footprint_gib`; in `requests`:
  `prompt_tokens found wall_s log turn2_wall_s turn2_log answer turn2_text footprint_gib`.
- `--selftest` checks, without a server: the footprint of its own process is above 0 and at most its lifetime maximum;
  `swap_mib()` and `vm()` parse; `build_prompt(1000)` holds the three passphrases; a path in `cmd` is cut to its base
  name. It prints `qwen4_ctx_mem selftest: OK`.
- The prompts are the needle prompts of commit `23ffb92` ("Commands of this track").

**Steps**

- [ ] 1. Write `scripts/dev/metal_buffer_probe.m` to the contract above. The kernel is one line:
  `kernel void fill(device uint *p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] = i; }`, dispatched with
  `dispatchThreads` over 4096 and then `size / 4` threads. Build it with the command above: no warning.
- [ ] 2. Run it three times: `$GPU "$DEV88_OUT/C0/metal_buffer_probe" >> "$DEV88_OUT/C0/probe.txt"`. Every line of the
  contract is there three times. Apply rules 1, 2 and 3 and write the verdicts down.
- [ ] 3. Commit `dev88: a probe of what a shared Metal buffer costs`.
- [ ] 4. Create `scripts/dev/qwen4_ctx_mem.py` with only the argument parser and `--selftest`; run the selftest: it fails
  on the missing readers. Move the code, run it again: `qwen4_ctx_mem selftest: OK`.
- [ ] 5. Build both tools (`$GPU bash scripts/build_qwen4.sh`, `bash scripts/build_qwen4_server.sh`) and run the baseline
  command as it stands in "Commands of this track".
  Expected in `base.json`: `prompt_tokens` 21579, `found` three times `true`, `killed` null, `idle_footprint_gib` 17.7 to
  17.8, `peak_footprint_gib` 26.1 to 26.3 (dev87 recorded 26.147 to 26.196). Another prompt length means another
  haystack: check `$NEEDLE`. A peak outside the range means the baseline has moved: stop and report.
  `max_footprint_gib` was never recorded before: expect the peak or up to 0.1 more. If it is higher, loading the model has
  a short peak of its own: write that down, and let C2 judge its limits on `peak_footprint_gib` instead.
- [ ] 6. Write the result page's first part, commit `dev88: the memory runner of the context work in the repository`.

**Acceptance**

- `python3 scripts/dev/qwen4_ctx_mem.py --selftest` prints `qwen4_ctx_mem selftest: OK`.
- `probe.txt` holds three complete runs; `base.json` is inside the ranges above.
- `grep -n "/Users/" scripts/dev/qwen4_ctx_mem.py scripts/dev/metal_buffer_probe.m` finds nothing.

**Traps**

- `--server-arg --state-dir` is an argparse error, because the value starts with a dash. Write `--server-arg=--state-dir`.
- The `footprint` tool's text files hold the full path of the server. They stay under `$DEV88_OUT`.
- `ps` or `vm_stat` do not show the process's cost: shared Metal buffers and file pages are counted elsewhere. Only
  `phys_footprint` is compared with the numbers of dev87. It leaves out the mapped dense weights, about 3 GiB by an
  estimate of `docs/REDLITE_DEV87_CONTEXT.md`.
- `mathMode` needs macOS 15: wrap it in `if (@available(macOS 15.0, *))` and print `math_mode=-1` otherwise.

**Result page:** title `# dev88: the Qwen4 state grows with the context in use`; section "What a shared buffer costs"
(the three probe runs as a table, the three verdicts, the default math mode) and section "How memory is measured" (the
runner's command, the baseline). A "Scope boundary" section from the start. Entries for shared files, CLAUDE.md:
`python3 scripts/dev/qwen4_ctx_mem.py ...   # dev88: footprint of redlite-qwen4-server over one needle prompt and a second turn, with a guard (docs/REDLITE_DEV88_MEMORY.md)`.

---

## C1: Four small memory fixes in the Qwen4 Metal state

**Outcome:** a conversation that never passes position 16384 holds about 0.2 GiB less at a 131072 context (computed),
and two defects around the MTP block are gone. Every output stays bit-identical.

**Files**

| Modify | Line | Search for |
| --- | ---: | --- |
| `native/redmetal_qwen4.m` | 905 | `id<MTLBuffer> agate, attn_ml, attn_acc;` |
| | 1089 | `{&g->blk_score, B * ((size_t)in->context / in->kpool + 1u)},` |
| | 1347 | `int rl_qwen4_metal_to_cpu(` |
| | 1386 | `void rl_qwen4_metal_get_stats(` |
| | 1545 | `const size_t nblocks = ((size_t)in->context + 31u) / 32u;` |
| | 1559 | `g->attn_ml = q4m_buf(` |
| | 2554 | `const uint32_t gb_room =` |
| | 2800 | `if (!q4m_scratch(g, in, n, error, cap)) return 0;` |
| | 2801 | `if (mtp && g->mtp_in.length <` |
| `native/redlite_native_qwen4.h` | 140 | `uint32_t kv_f16;` |
| `native/redlite_native_qwen4_metal_test.c` (test) | 338 | `rl_qwen4_metal_mtp_fill(m, &hs[0][0], toks, STEPS - 1u` |
| | 393 | `printf("redlite-qwen4 Metal MTP draft head` |
| | 968 | `if (!long_prefill(m, 0u, P, err, sizeof(err))` |
| | 1146 | `const int rc4 = rc3 \|\| long_check(` |

**Interfaces**

- Consumes: `q4m_buf`, `q4m_kv_drain`, `rl_attn_auto_blk` as they are.
- Produces, at the end of `rl_qwen4_metal_stats`, filled by `rl_qwen4_metal_get_stats` from the live object:

```c
    uint32_t kept_buffers;                 /* dev88: Metal buffers the backend holds for the life of the session */
    uint32_t mtp_kv_inflight;              /* dev88: K/V-only steps of the MTP block not waited for yet (0 to 2) */
    uint64_t blk_score_bytes;              /* dev88: the indexer's block scores, 0 before the first pass past its top-k */
    uint32_t attn_blocks;                  /* dev88: K/V blocks the attention partials have room for */
```

- `Q4Metal` gains `uint32_t attn_blocks;`.
- `static int q4m_blk_score(Q4Metal *g, const rl_qwen4_info *in, uint32_t n, uint32_t end, char *error, size_t cap);`

**Decisions**

1. **`mtp_in`.** A longer buffer goes into a local first. When it is nil the old one stays and the error is today's
   `Qwen4 Metal allocation failed`. Otherwise the field is set, then the old one leaves `keep` with
   `removeObjectIdenticalTo:`.
2. **`rl_qwen4_metal_to_cpu`** starts, right after its "not open" check, with
   `if (!q4m_kv_drain(g, error, cap)) return 0;`.
3. **`blk_score`** leaves the table of `q4m_scratch` and gets its own function. Size in bytes:
   `n * (min(context, end rounded up to 16384) / kpool + 1) * 4`, in 64-bit arithmetic, `end` being the position after the
   pass. When the buffer is long enough: nothing. Otherwise the field is set to nil, a new buffer allocated, no copy:
   it carries nothing between passes. Error: `Qwen4 Metal scratch allocation failed (%u tokens)` with `n`. The 16384 is
   fixed and has nothing to do with `RL_QWEN4_GROW`. `q4m_forward` calls it right after `q4m_scratch`, only when
   `(p0 + n) / kp > in->idx_top_k / kp`. Before the first such pass the buffer is nil, which is safe: the buffer is bound
   and read only on passes past the indexer's top-k (lines 2383, 2418, 2927).
4. **Attention partials.** `g->attn_blocks = MIN((context + 31) / 32, MAX(4096, (context + 255) / 256))`. It sizes `attn_ml`
   and `attn_acc` in place of `nblocks`, and line 2554 becomes
   `const uint32_t gb_room = g->attn_blocks / gb_nbmax;`. Nothing changes up to a 131072 context. At 262144 it saves about
   64 MiB, and a chunk past the top-k goes in groups of 455 tokens instead of 910, as at 131072. 4096 blocks are enough:
   this backend's decode attention uses blocks of 128 positions below 12288 and of 256 above (`rl_attn_auto_blk`).
5. `scratch_tokens` and the rest of `q4m_scratch` stay as they are.

**Steps**

- [ ] 1. Record the state before: `$GPU env RL_QWEN4_LONG_TEST=262100 .deps/redmetal/redlite-qwen4-metal-test`, output to
  `$DEV88_OUT/C1/long_before.log` (build the test first with the fast loop).
- [ ] 2. Add the four stats fields. In `rl_qwen4_metal_get_stats` copy `g->stats`, then set the four from `g->keep.count`,
  `g->kv_n`, `g->blk_score.length` and `g->attn_blocks`; set `attn_blocks` to the old `nblocks` for now. Compile check passes.
- [ ] 3. The four fixes, one at a time, in the order below. For each: add its test, run the fast loop and see the failure
  named here, implement the fix, run the fast loop green, commit test and fix together. So the suite is green at every
  commit. The tests follow the table.

  | Order | Decision | Test | The failure before the fix | Commit |
  | --- | --- | --- | --- | --- |
  | a | 1, `mtp_in` | `mtp_check`, the fill | `left 1 buffers behind` | `dev88: a replaced MTP input buffer is released` |
  | b | 2, `rl_qwen4_metal_to_cpu` | `mtp_check`, the new block | `2 before (want 2), 2 after` | `dev88: the copy to the CPU reference waits for the MTP block's K/V steps` |
  | c | 4, attention partials | `sizes_check` | `context 262144: 8192 partial blocks, not 4096` | `dev88: attention partials no larger than a 131072 context needs` |
  | d | 3, `blk_score` | `long_check`, the prefix | `134316032 bytes of block scores before the top-k` | `dev88: block scores sized from the positions in use` |

  **Test a.** In `mtp_check`, around the `rl_qwen4_metal_mtp_fill` call of line 338:

```c
        rl_qwen4_metal_stats k0, k1;
        rl_qwen4_metal_get_stats(m, &k0);
        /* the fill as it is today */
        rl_qwen4_metal_get_stats(m, &k1);
        if (k1.kept_buffers != k0.kept_buffers) {
            fprintf(stderr, "qwen4 metal test failed: an MTP fill of %d tokens left %u buffers behind\n", STEPS - 1, k1.kept_buffers - k0.kept_buffers); goto out;
        }
```

  The second `get_stats` goes between the fill and the `rl_qwen4_metal_mtp_step` that follows it, so split that `if` in
  two.

  **Test b.** In `mtp_check`, a new block after the one that prints `Metal MTP draft head`:

```c
    {   /* dev88: the copy to the reference waits for the block's K/V steps still in flight */
        const rl_qwen4_info *in = rl_qwen4_get_info(m);
        const char *sw = getenv("RL_QWEN4_MTP_KV");
        const uint32_t want = sw && atoi(sw) == 0 ? 0u : 2u;
        const size_t kvw = (size_t)in->n_head_kv * in->head_dim, at = (size_t)m->layers[LAYERS].index * in->context * kvw, n = STEPS * kvw;
        float *rows = (float *)malloc(n * sizeof(float));
        rl_qwen4_metal_stats s0, s1;
        int ok = rows && rl_qwen4_metal_mtp_step(m, hs_last_h, 5u, STEPS - 2u, NULL, NULL, NULL, err, sizeof(err)) &&
                 rl_qwen4_metal_mtp_step(m, hs_last_h, 7u, STEPS - 1u, NULL, NULL, NULL, err, sizeof(err));
        rl_qwen4_metal_get_stats(m, &s0);
        ok = ok && rl_qwen4_metal_to_cpu(m, err, sizeof(err));
        rl_qwen4_metal_get_stats(m, &s1);
        if (ok) memcpy(rows, m->kcache + at, n * sizeof(float));
        ok = ok && s0.mtp_kv_inflight == want && s1.mtp_kv_inflight == 0u && rl_qwen4_metal_to_cpu(m, err, sizeof(err)) &&
             memcmp(rows, m->kcache + at, n * sizeof(float)) == 0;
        free(rows);
        if (!ok) { fprintf(stderr, "qwen4 metal test failed: copy with MTP K/V steps in flight: %u before (want %u), %u after (%s)\n", s0.mtp_kv_inflight, want, s1.mtp_kv_inflight, err); goto out; }
    }
```

  **Test d.** In `long_check`, the prefix of line 968 in three parts, so that the chunks stay the same:

```c
    uint32_t done = 0;
    if (P >= 4096u) {   /* dev88: block scores for the positions in use: none within the top-k, then 2048 rows of 16384 / 4 + 1 */
        rl_qwen4_metal_stats sb;
        if (!long_prefill(m, 0u, 2048u, err, sizeof(err))) LFAIL("prefix: %s", err);
        rl_qwen4_metal_get_stats(m, &sb);
        if (sb.blk_score_bytes != 0u) LFAIL("%llu bytes of block scores before the top-k", (unsigned long long)sb.blk_score_bytes);
        if (!long_prefill(m, 2048u, 2048u, err, sizeof(err))) LFAIL("prefix: %s", err);
        rl_qwen4_metal_get_stats(m, &sb);
        if (sb.blk_score_bytes != 33562624u) LFAIL("%llu bytes of block scores at 4096", (unsigned long long)sb.blk_score_bytes);
        done = 4096u;
    }
    /* then the old line with long_prefill(m, done, P - done, ...) */
```

  **Test c.** A new function, called as `rc3 || sizes_check(path, &fixture) || long_check(...)`:

```c
/* dev88: room for the attention partials by context: blocks of 32 up to 131072 positions, no more above */
static int sizes_check(const char *path, const rl_qwen4_fixture *base) {
    static const uint32_t ctx[4] = { 40u, 65536u, 131072u, 262144u }, want[4] = { 2u, 2048u, 4096u, 4096u };
    rl_qwen4_fixture fx = *base;
    fx.n_layer = L_LAYERS;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", &fx, 0u), "cannot write %s", path);
    for (int i = 0; i < 4; ++i) {
        char err[512] = "";
        rl_qwen4 *m = NULL;
        rl_qwen4_metal_stats st;
        CHECK(rl_qwen4_open(path, NULL, ctx[i], 1, &m, err, sizeof(err)), "open: %s", err);
        const int ok = rl_qwen4_metal_open(m, 64u, err, sizeof(err));
        rl_qwen4_metal_get_stats(m, &st);
        rl_qwen4_metal_close(m); rl_qwen4_close(m);
        CHECK(ok && st.attn_blocks == want[i], "context %u: %u partial blocks, not %u (%s)", ctx[i], st.attn_blocks, want[i], err);
    }
    printf("redlite-qwen4 Metal partials test: OK (2, 2048, 4096, 4096 blocks at contexts of 40, 65536, 131072, 262144)\n");
    return 0;
}
```

- [ ] 4. Fast loop green (both runs, float32 and half). Then step 1's command again into `long_after.log`.
- [ ] 5. Memory, one run. First `bash scripts/build_qwen4_server.sh`: the server built in step 2 has none of the fixes.
  Then the baseline command with `--tag c1 --out "$DEV88_OUT/C1"`.
- [ ] 6. Write the result page's section, commit `dev88: result page, the four memory fixes`.

**Acceptance**

- The fast loop ends with `Built`, and `metal.log` holds `Metal partials test: OK` four times.
- The three lines of `redlite-qwen4 Metal long context test` are the same in `long_before.log` and `long_after.log`:
  `diff <(grep -A2 'Metal long context test' long_before.log) <(grep -A2 'Metal long context test' long_after.log)`
  prints nothing.
- `c1.json` against `base.json`: the same `answer` and `turn2_text`, `peak_footprint_gib` lower by 0.1 to 0.25.
- The real-model checks run once, at the end of C2, on both packages.

**Measurement:** step 5 only. Expected 25.96 GiB (computed: scores of 2048 rows over 32768 positions, 64 MiB instead of
256). It is a footprint, not a speed: one run is enough, dev87's repeats agree within 0.002 GiB. Write the number next
to the computed one. If the peak did not fall, check first that the server was built after the last fix (the file times
of `.deps/redmetal/redlite-qwen4-server` and `native/redmetal_qwen4.m`); if it was, keep the change (it is correct either
way) and say so.

**Traps**

- `q4m_forward` exchanges `mtp_in`, `rope` and `pool_rope` for a K/V step's own buffers after line 2807 and puts them back
  at the label `done:`. Every new `return 0` must come before `id<MTLBuffer> own_in[3]`, or those buffers are lost.
- `sel_dev` is addressed with `scratch_tokens` as stride (line 2419). Sizing the scores by touching `scratch_tokens` gives
  wrong kept blocks past position 2048 and nothing else, so short tests pass.
- Do not tie `attn_blocks` to the state's capacity later on: a small capacity makes `gb_room` 0, line 2558 then
  chooses other kernels, and the outputs are no longer bit-identical.
- `keep` is the only owner of `mtp_in`'s old buffer and of every layer buffer; the fields of `q4m_layer` are
  `__unsafe_unretained`. Remove from `keep` after the field has changed, never before.

**Result page:** section "Four fixes": what each was, its test, the footprint before and after. Entries for shared
files, CHANGELOG: "Qwen4 Metal: the indexer's block scores are sized from the positions in use; an MTP input buffer
replaced by a longer one is released; the attention partials of a context above 131072 take no more than at 131072; the
copy to the CPU reference waits for the MTP block's steps in flight." WHAT_DID_NOT_WORK: only if the footprint did
not fall.

---

## C2: State that grows with the context in use

**Outcome:** at a 131072 context, a 21,579-token prompt peaks at 21.5 GiB or less instead of 26.15, with the same text.

**Files**

| Modify | Line | Search for |
| --- | ---: | --- |
| `native/redmetal_qwen4.m` | 938 | `uint32_t max_cells, ple_hist, ple_pos, position, scratch_tokens;` |
| | 1253 | `static int q4m_kv_drain(` (`q4m_grow` goes right after it) |
| | 1338 | `"state size does not match its header"` |
| | 1386 | `void rl_qwen4_metal_get_stats(` |
| | 1520 to 1525 | `/* 32 positions more: attn_fa_b2 reads whole key blocks of 32 (masked) */` |
| | 1535 | `#undef Q4M_WRAP` in `rl_qwen4_metal_open`, after the layer loop |
| | 2798 | `"context of %u positions is full"` |
| `native/redlite_native_qwen4.h` | 217 | `int rl_qwen4_metal_state_load(` |
| `scripts/build_qwen4_metal.sh` | 22 | `RL_QWEN4_STATE_SG=1` |
| `scripts/dev/qwen4_metal_check.sh` | 31 | `fail=0`, `parity()`, `gen()`, `verify()`, `exit $fail` |
| `scripts/dev/qwen4_server_check.py` | 66 | `def stop(srv)`, `def state_check(args)`, `def main()` |
| `native/redlite_native_qwen4_metal_test.c` (test) | 1140 | `state_check(path, &with_mtp, 64u, 1, 13u)` |

**Interfaces**

- Consumes: C0's verdicts and runner; C1's `kept_buffers` and `mtp_kv_inflight`.
- Produces:

```c
/* redlite_native_qwen4.h, after rl_qwen4_metal_state_load */
/* dev88: room in the Metal state for `positions` positions (clamped to the context), allocated now instead of by the pass
 * that needs it. 1 done or already there; 0 with the reason: the session is then unchanged and can go on within the
 * capacity it has. The state starts at RL_QWEN4_GROW positions (default 16384; 0 = the whole context at open) and grows
 * by itself in such steps. */
int rl_qwen4_metal_reserve(rl_qwen4 *m, uint32_t positions, char *error, size_t cap);

/* rl_qwen4_metal_stats, after C1's fields */
    uint32_t state_positions;              /* dev88: positions the K/V rows and indexer keys have room for */
    uint32_t state_grows;                  /* dev88: times they were replaced by longer ones (the first allocation not counted) */
    uint64_t state_bytes;                  /* dev88: bytes of those buffers, the MTP block's too */
    uint64_t state_copied;                 /* dev88: bytes the grows copied (the MTP block's only once the block has run) */
```

- `Q4Metal` gains `uint32_t state_cap, grow_step; int mtp_used;`. `static int q4m_grow(rl_qwen4 *m, uint32_t need, char *error, size_t cap);`
- The log line of `RL_QWEN4_GROW_LOG=1`, on stderr, which two scripts count and C3 reads:
  `[redlite-qwen4] state grown from %u to %u positions: %.0f MiB copied in %.1f ms, %.1f of %.1f GiB of GPU memory allocated`
  (the last two: `dev.currentAllocatedSize` after the grow, `dev.recommendedMaxWorkingSetSize`).

**Decisions**

- The capacity is `need` rounded up to a multiple of the step, at most the context. Linear steps, no doubling: doubling
  would waste up to the size in use, which is what this change removes. No rounding to `kpool` is needed: the 33 spare
  rows of the pooled blocks cover it.
- Each layer's sizes are today's formulas with the capacity in place of the context: K and V
  `(cap + 32) * n_head_kv * head_dim * kv_elem`, raw keys `cap * idx_dim * 4`, pooled blocks `(cap / kpool + 33) * idx_dim * 4`.
- The order inside a grow is fixed: drain the MTP K/V steps, then for one buffer at a time: new buffer (it enters
  `keep`), copy the **whole** old buffer, set the field, remove the old one from `keep`.
- The MTP block's rows are copied only once the block has written any: `g->mtp_used`. Not `g->mtp`: that one says that the
  backend *can* run the block (the file has it and the cache holds its experts) and is 1 in a server started without
  `--mtp` too, because the option only sets the server's own `c.mtp`. Such a server never touches the block's buffers,
  and copying zeros would make them resident for the first time, up to 0.58 GiB at 131072.
  `mtp_used` becomes 1 in two places, each right after the call of `q4m_grow`: in `q4m_forward` when `mtp` is not NULL
  (every pass of the block goes through there, fills and K/V-only steps too), and in `rl_qwen4_metal_state_load` when
  `with_mtp` is set. Nothing sets it back: a reset leaves the buffers resident anyway. The buffers themselves are always
  replaced, because `rl_qwen4_metal_to_cpu` reads them.
- `q4m_grow` is called in four places and nowhere else: at open after the layer loop with `need` 1 (one step, or the
  whole context at step 0), in place of the four allocations; in `q4m_forward` with `p0 + n`, right after the "is full"
  check and before `q4m_scratch`; in `rl_qwen4_metal_state_load` with `h.position`, after the size check and before the
  reading walk, so that a refused header still leaves the session untouched; in `rl_qwen4_metal_reserve`.
- A failure returns 0 with today's text, `attention cache allocation failed (%u positions)`, the number being the
  capacity it asked for. The session stays valid at its old capacity and position. Buffers already replaced stay
  longer; the next attempt skips them.
- What the server does with a failed grow does not change in C2: a request ends with an error, the live state is
  dropped, and a checkpoint whose load fails is deleted (`if (!ok) { unlink(path);`). That is accepted until C3, which
  reserves before both. Before C3's budget a grow fails only when `newBufferWithLength` returns nil, and the server's
  source belongs to track A in this wave.
- If C0's rule 1 chose the blit: the `memcpy` line becomes one blit command buffer on `g->eng->queue`, committed, waited
  for and its status checked before the field is set. Nothing else changes.
- The default step is on, `16384`, only if every check of this package passes and the medians of "Measurement" hold.
  Otherwise the default becomes 0 (one constant in `rl_qwen4_metal_open`), the code stays, and the report says why.

The body, because its order is the point of the package (written against `ee851cb`, not compiled):

```c
/* dev88: room for `need` positions in the K/V rows and indexer keys of every attention layer and of the MTP block */
static int q4m_grow(rl_qwen4 *m, uint32_t need, char *error, size_t cap) {
    Q4Metal *g = (__bridge Q4Metal *)m->metal;
    const rl_qwen4_info *in = &m->info;
    if (need <= g->state_cap) return 1;
    const uint64_t step = g->grow_step ? g->grow_step : in->context, up = ((uint64_t)need + step - 1u) / step * step;
    const uint32_t want = up < in->context ? (uint32_t)up : in->context;
    /* test hooks: a grow past N positions fails; the K-th buffer a grow allocates (from 1) comes back nil */
    const char *mx = getenv("RL_QWEN4_GROW_MAX"), *fl = getenv("RL_QWEN4_GROW_FAIL");
    const unsigned long lim = mx ? strtoul(mx, NULL, 10) : 0ul, fail_at = fl ? strtoul(fl, NULL, 10) : 0ul;
    unsigned long nth = 0;
    if (lim && want > lim) { snprintf(error, cap, "attention cache allocation failed (%u positions)", want); return 0; }
    if (!q4m_kv_drain(g, error, cap)) return 0;   /* they write these buffers; every other pass has been waited for */
    const size_t kvw = (size_t)in->n_head_kv * in->head_dim * g->kv_elem, ix = (size_t)in->idx_dim * sizeof(float);
    /* 32 positions more: attn_fa_b2 reads whole key blocks of 32 (masked); 33 blocks more: q4_idx_score_mm reads whole tiles */
    const size_t bytes[4] = {((size_t)want + 32u) * kvw, ((size_t)want + 32u) * kvw, (size_t)want * ix, ((size_t)(want / in->kpool) + 33u) * ix};
    const double t0 = q4m_ms();
    uint64_t copied = 0;
    for (uint32_t l = 0; l < in->n_layer + (in->has_mtp ? 1u : 0u); ++l) {
        if (m->layers[l].recurrent) continue;
        q4m_layer *t = &g->layers[l];
        __unsafe_unretained id<MTLBuffer> *slot[4] = {&t->kcache, &t->vcache, &t->idx_raw, &t->idx_pool};
        const int live = l < in->n_layer || g->mtp_used;   /* a block that never ran has nothing to keep and is not resident */
        for (int k = 0; k < 4; ++k) {
            @autoreleasepool {
                id<MTLBuffer> old = *slot[k];   /* strong: alive to the end of this block */
                if (old && old.length >= bytes[k]) continue;   /* a grow that failed half-way got this far */
                id<MTLBuffer> b = ++nth == fail_at ? nil : q4m_buf(g, bytes[k]);
                if (!b) { snprintf(error, cap, "attention cache allocation failed (%u positions)", want); return 0; }
                /* the whole buffer, not the rows below the position: the MTP block writes ahead of the trunk */
                if (old && live) { memcpy(b.contents, old.contents, old.length); copied += old.length; }
                *slot[k] = b;
                if (old) [g->keep removeObjectIdenticalTo:old];
            }
        }
    }
    const uint32_t from = g->state_cap;
    g->state_cap = want;
    if (!from) return 1;
    g->stats.state_grows++;
    g->stats.state_copied += copied;
    if (getenv("RL_QWEN4_GROW_LOG"))
        fprintf(stderr, "[redlite-qwen4] state grown from %u to %u positions: %.0f MiB copied in %.1f ms, %.1f of %.1f GiB of GPU memory allocated\n",
                from, want, (double)copied / 1048576.0, q4m_ms() - t0, (double)g->eng->dev.currentAllocatedSize / 1073741824.0,
                (double)g->eng->dev.recommendedMaxWorkingSetSize / 1073741824.0);
    return 1;
}
```

**Steps**

- [ ] 1. Header: the declaration and the four stats fields. In `redmetal_qwen4.m`: the three ivars; in `rl_qwen4_metal_open`,
  next to the `RL_QWEN4_KV_F16` read, `g->grow_step` from `RL_QWEN4_GROW` (unset 16384, else `strtoul`); `state_cap` set to the
  context after the layer loop; `get_stats` fills `state_positions` from it and `state_bytes` with the sum of the four
  lengths over `n_layer + has_mtp` layers; `rl_qwen4_metal_reserve` returns 1. The compile check passes.
- [ ] 2. Write `grow_check` and `grow_fail_check` in the test file, below `state_check`. The code was not compiled; its
  calls, numbers and assertions are binding, its layout is not. The two sessions make the same calls; the comments give
  the capacity with step 8.

```c
enum { G_CTX = 45, G_ROWS = 54 };
typedef struct {
    float lg[G_ROWS][VOCAB];                 /* every logits row of the run, in call order */
    uint32_t n, fly[2];                      /* rows; MTP K/V steps in flight before and after the reserve */
    char *blob; size_t len;                  /* the state saved at position 22, the MTP rows too */
    rl_qwen4_metal_stats save, end;
} grow_run;

static int grow_once(const char *path, const char *step, grow_run *o) {
    static float hs[STEPS][W], hh[3 * W], lg3[3 * VOCAB];
    char err[512] = "";
    rl_qwen4 *m = NULL;
    rl_qwen4_metal_stats st;
    uint32_t toks[G_CTX], v[3];
    int rc = 1;
    for (uint32_t i = 0; i < G_CTX; ++i) toks[i] = test_token(i);
    for (uint32_t i = 0; i < STEPS; ++i) for (uint32_t j = 0; j < W; ++j) hs[i][j] = 0.25f * sinf((float)(i * 31u + j) * 0.37f);
    memset(o, 0, sizeof(*o));
    setenv("RL_QWEN4_GROW", step, 1);
#define GFAIL(...) do { fprintf(stderr, "qwen4 metal test failed: state growth, step %s: ", step); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); goto out; } while (0)
#define G(call) do { if ((call) != 1) GFAIL("%s: %s", #call, err); } while (0)
#define ROW (o->lg[o->n++])
#define OPEN() do { G(rl_qwen4_open(path, NULL, G_CTX, 4, &m, err, sizeof(err))); G(rl_qwen4_metal_open(m, 64u, err, sizeof(err))); } while (0)
#define CHUNK(from, n) G(rl_qwen4_metal_prefill(m, toks + (from), (n), ROW, NULL, err, sizeof(err)))
#define FILL(from, n) G(rl_qwen4_metal_mtp_fill(m, hs[from], toks + (from), (n), (from), err, sizeof(err)))
#define STEPS_TO(from, to) for (uint32_t i = (from); i < (to); ++i) G(rl_qwen4_metal_step(m, toks[i], ROW, NULL, err, sizeof(err)))
#define DRAFTS(from, to) for (uint32_t i = (from); i < (to); ++i) G(rl_qwen4_metal_mtp_step(m, hs[i], toks[i], i, ROW, NULL, NULL, err, sizeof(err)))
    OPEN();
    rl_qwen4_metal_get_stats(m, &st);
    if (!st.verify3 || !st.gpu_select) GFAIL("the three-row verify or the GPU block choice is off");
    CHUNK(0u, 5u); FILL(0u, 5u);
    CHUNK(5u, 7u); FILL(5u, 7u);                                                        /* 8 -> 16 */
    G(rl_qwen4_metal_mark(m, err, sizeof(err)));
    for (uint32_t i = 12u; i < 14u; ++i) G(rl_qwen4_metal_mtp_step(m, hs[i], toks[i], i, NULL, NULL, NULL, err, sizeof(err)));
    rl_qwen4_metal_get_stats(m, &st); o->fly[0] = st.mtp_kv_inflight;
    G(rl_qwen4_metal_reserve(m, 17u, err, sizeof(err)));                                /* 16 -> 24, two K/V steps in flight */
    rl_qwen4_metal_get_stats(m, &st); o->fly[1] = st.mtp_kv_inflight;
    CHUNK(12u, 5u);
    DRAFTS(14u, 17u);                                                                  /* they read rows 12 and 13 */
    STEPS_TO(17u, 23u);
    v[0] = toks[23]; v[1] = (toks[24] + 1u) % VOCAB;
    G(rl_qwen4_metal_verify(m, v, 2u, lg3, hh, err, sizeof(err)));                       /* 24 -> 32: rows 23 and 24 */
    for (uint32_t r = 0; r < 2u; ++r) memcpy(ROW, lg3 + r * VOCAB, VOCAB * sizeof(float));
    G(rl_qwen4_metal_take_back(m, 1u, err, sizeof(err)));
    STEPS_TO(24u, 31u);
    v[0] = toks[31]; v[1] = (toks[32] + 1u) % VOCAB; v[2] = (toks[33] + 1u) % VOCAB;
    G(rl_qwen4_metal_verify(m, v, 3u, lg3, hh, err, sizeof(err)));                       /* 32 -> 40: rows 31, 32 and 33 */
    for (uint32_t r = 0; r < 3u; ++r) memcpy(ROW, lg3 + r * VOCAB, VOCAB * sizeof(float));
    G(rl_qwen4_metal_take_back(m, 2u, err, sizeof(err)));
    FILL(17u, 15u); DRAFTS(32u, 33u); STEPS_TO(32u, 34u);
    G(rl_qwen4_metal_rewind(m, err, sizeof(err)));                                      /* to 12, marked at capacity 16 */
    for (uint32_t i = 12u; i < G_CTX; ++i) toks[i] = test_token(i + 11u);
    CHUNK(12u, 9u); FILL(12u, 9u); STEPS_TO(21u, 22u);
    {
        FILE *f = open_memstream(&o->blob, &o->len);
        const int ok = f && rl_qwen4_metal_state_save(m, 1, f, err, sizeof(err));
        if (f) fclose(f);
        if (!ok) GFAIL("save: %s", err);
    }
    rl_qwen4_metal_get_stats(m, &o->save);
    rl_qwen4_metal_close(m); rl_qwen4_close(m); m = NULL;
    OPEN();                                                                            /* a restart: capacity 8 again */
    {
        FILE *f = fmemopen(o->blob, o->len, "rb");
        const int ok = f && rl_qwen4_metal_state_load(m, 1, f, o->len, err, sizeof(err));   /* 8 -> 24 */
        if (f) fclose(f);
        if (!ok) GFAIL("load: %s", err);
    }
    G(rl_qwen4_metal_reserve(m, 25u, err, sizeof(err)));                                /* 24 -> 32 before the block's first pass */
    DRAFTS(22u, 24u);                                                                  /* they read the block's loaded rows 0 to 21 */
    STEPS_TO(22u, (uint32_t)G_CTX);                                                    /* -> 40 -> 45 */
    if (rl_qwen4_metal_step(m, toks[0], lg3, NULL, err, sizeof(err)) || !strstr(err, "is full")) GFAIL("a step past the context: %s", err);
    rl_qwen4_metal_get_stats(m, &o->end);
    if (o->n != G_ROWS) GFAIL("%u logits rows, not %d", o->n, G_ROWS);
    rc = 0;
out:
    if (m) { rl_qwen4_metal_close(m); rl_qwen4_close(m); }
    return rc;
}
```

  `grow_check(const char *path, const rl_qwen4_fixture *fx)` writes the fixture, runs `grow_once(path, "0", &a)` and
  `grow_once(path, "8", &b)` (`static grow_run a, b;`), then fails unless all of these hold:

```c
    memcmp(a.lg, b.lg, sizeof(a.lg)) == 0                              /* print the first row that differs */
    a.len == b.len && memcmp(a.blob, b.blob, a.len) == 0
    a.save.state_grows == 0 && a.save.state_positions == G_CTX
    b.save.state_grows == 4 && b.save.state_positions == 40
    b.end.state_grows == 4 && b.end.state_positions == G_CTX
    a.fly[0] == fly && a.fly[1] == fly && b.fly[0] == fly && b.fly[1] == 0   /* fly: 2, or 0 when RL_QWEN4_MTP_KV=0 */
    a.save.kept_buffers == b.save.kept_buffers
    b.save.state_bytes == (N_ATT + 1u) * layer_bytes(fx, 40u, elem)          /* elem: save.kv_f16 ? 2 : 4 */
```

  with, above both functions:

```c
/* bytes of one attention layer's K, V, raw keys and pooled blocks at a capacity, spare rows included */
static uint64_t layer_bytes(const rl_qwen4_fixture *fx, uint32_t cap, uint32_t elem) {
    return 2ull * (cap + 32u) * fx->n_head_kv * fx->head_dim * elem + 4ull * cap * fx->idx_dim + 4ull * (cap / fx->kpool + 33u) * fx->idx_dim;
}
```

  `grow_fail_check(path, fx)`, on the same fixture, `toks` as above and context `G_CTX`. The reference session
  (`RL_QWEN4_GROW=0`): prefill 12, prefill 4, the step at 16 gives `ref`, its `kept_buffers` give `kept`. Then one session
  with `RL_QWEN4_GROW=8` for each row of a table of hooks. K = 1, 3 and 6 fail on the first buffer, in the middle of the
  first layer and in the second layer, after some buffers were already replaced:

```c
    static const char *const hook[][2] = {{"RL_QWEN4_GROW_MAX", "16"}, {"RL_QWEN4_GROW_FAIL", "1"}, {"RL_QWEN4_GROW_FAIL", "3"}, {"RL_QWEN4_GROW_FAIL", "6"}};
    /* for each: open, prefill 12 (capacity 8 -> 16). No pass of the MTP block has run, so only the trunk's rows were copied: */
    stats.mtp == 1 && stats.state_copied == N_ATT * layer_bytes(fx, 8u, elem)
    /* setenv(hook[i][0], hook[i][1], 1) */
    rl_qwen4_metal_prefill(m, toks + 12, 8u, ...) == 0 && strcmp(err, "attention cache allocation failed (24 positions)") == 0
    rl_qwen4_metal_position(m) == 12 && stats.state_positions == 16 && stats.state_grows == 1
    rl_qwen4_metal_reserve(m, 1000u, ...) == 0 && strcmp(err, "attention cache allocation failed (45 positions)") == 0
    rl_qwen4_metal_prefill(m, toks + 12, 4u, ...) == 1                 /* the conversation goes on within its capacity */
    /* unsetenv(hook[i][0]) */
    rl_qwen4_metal_reserve(m, 1000u, ...) == 1 && stats.state_positions == 45
    rl_qwen4_metal_step(m, toks[16], lg, ...) == 1 && memcmp(lg, ref, sizeof(lg)) == 0
    stats.kept_buffers == kept                                         /* no old buffer left behind, none dropped twice */
```

  Both functions copy the value of `RL_QWEN4_GROW` they found into a local array before the first `setenv` (the pointer
  `getenv` returned is not valid after it), and on every way out restore it, or unset it, and unset
  the hook. They print `redlite-qwen4 Metal state growth test (pooled blocks of %u): OK (...)` and
  `redlite-qwen4 Metal state growth failure test: OK`.
- [ ] 3. Call them in `suite()` after the last `state_check` of `rc2`, on `with_verify` and on a copy with the real files'
  block and head size: `rl_qwen4_fixture grow4 = with_verify; grow4.kpool = 4u; grow4.head_dim = 256u;`. Fast loop: it fails
  with step 8 on `state_grows` (0, not 4), and nothing before it fails.
- [ ] 4. Implement `q4m_grow`, the call at open in place of lines 1520 to 1525, the call in `q4m_forward`, the call in
  `rl_qwen4_metal_state_load`, and `rl_qwen4_metal_reserve` (it clamps to the context and calls `q4m_grow`). Remove the
  temporary assignment of `state_cap`; set `mtp_used` in its two places. Compile check, then the fast loop: green.
- [ ] 5. Prove that the test sees the two mistakes it is there for. Temporarily (a) copy only `g->position` rows instead of
  the whole buffer: the fast loop must fail with different logits; (b) remove the drain: it must fail on `fly[1]`.
  Undo both, green again. Write the two failure lines in the report.
- [ ] 6. Commit `dev88: the Qwen4 state grows in steps of RL_QWEN4_GROW positions`.
- [ ] 7. `scripts/build_qwen4_metal.sh`: a third run after line 22,
  `RL_QWEN4_GROW=8 "$OUT/redlite-qwen4-metal-test"   # dev88: every check again with the state growing inside it`. Fast loop
  green. Commit `dev88: the Metal suite once more with a small growth step`.
- [ ] 8. The two real-model scripts. A run made with `RL_QWEN4_GROW` set must fail when nothing grew.
  `qwen4_metal_check.sh`: after `fail=0`

```bash
GROW="${RL_QWEN4_GROW:-0}"; grown=0   # dev88: with a small step the state must grow somewhere in the run
if (( GROW > 0 )); then export RL_QWEN4_GROW_LOG=1; fi
count_grows() { if (( GROW > 0 )); then grown=$(( grown + $(grep -c '^\[redlite-qwen4\] state grown' "$1") )); fi; }
```

  `count_grows "$OUT/$name.log"` in `parity`, `count_grows "$OUT/$1.err"` in `gen`, `count_grows "$OUT/$1.log"` in `verify`,
  each right after the program ran and its exit status was kept; before `exit $fail`:

```bash
if (( GROW > 0 )); then
  if (( grown > 0 )); then echo "qwen4.state_grow: OK ($grown grows at RL_QWEN4_GROW=$GROW)"
  else echo "qwen4.state_grow: NONE (nothing grew at RL_QWEN4_GROW=$GROW: use --long or a smaller step)"; fail=1; fi
fi
```

  `qwen4_server_check.py`: `GROW = int(os.environ.get("RL_QWEN4_GROW") or 0)` and a list `GROWS = []` at module level;
  `main` sets `os.environ["RL_QWEN4_GROW_LOG"] = "1"` when `GROW > 0`; `stop` appends the number of stderr lines that start with
  `[redlite-qwen4] state grown`; with `GROW > 0` the plain check adds `results["state grow"] = sum(GROWS) > 0` and the state
  check ends with a `PASS` or `FAIL  the state grew N times at RL_QWEN4_GROW=...` line that counts in `ok`.
  `python3 -m py_compile` and `bash -n` pass. Commit `dev88: the real-model checks can require a grow`.
- [ ] 9. `$GPU scripts/dev/local_ci.sh`: `LOCAL CI: PASS`.
- [ ] 10. Build both tools (`$GPU bash scripts/build_qwen4.sh`, `bash scripts/build_qwen4_server.sh`), then the three
  real-model checks with a small step, one after the other:

```bash
RL_QWEN4_GROW=1024 REDLITE_QWEN4_PLE="$PLE" REDLITE_QWEN4_CACHE_MIB=18432 $GPU scripts/dev/qwen4_metal_check.sh "$MODEL" --long
RL_QWEN4_GROW=128 $GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --mtp --mtp-depth 2
RL_QWEN4_GROW=1024 $GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --state --mtp
```

  The second uses 128: its conversations end below 1024 positions, so a step of 1024 would never grow.
- [ ] 11. The measurement below. Then the result page, commit `dev88: result page, a state that grows`.

**Acceptance**

- `LOCAL CI: PASS`, and `grep -c 'Metal state growth test.*OK' "${TMPDIR:-/tmp}/redlite-local-ci/native.log"` prints 12
  (three runs of the suite, two K/V precisions, two fixtures); the same with `Metal state growth failure test`.
- Check 1: exit 0, every `qwen4.` line `OK`, among them `qwen4.state_grow: OK (8 grows at RL_QWEN4_GROW=1024)` (computed: two
  in each of the four runs over 2545 ids; another number above 0 is a pass, but explain it).
- Check 2: `PASS  state grow` and `QWEN4 SERVER CHECK: YES (--mtp --mtp-depth 2)`. Check 3: the grow line `PASS` and
  `QWEN4 STATE CHECK: YES (--mtp --mtp-depth 1)`.
- `cmp` of the stored states prints nothing (below).

**Measurement** (M4 Max 48 GiB, `MODEL`, context 131072, `--mtp`, chunks of 2048; `$NEEDLE` as in C0)

All runs use one server, built once after step 9. "Footprint" is `max_footprint_gib` (C0, step 5 says when not).

1. *Footprint and speed.* Six runs of the baseline command with `--out "$DEV88_OUT/C2"`, alternated A B A B A B after one
   discarded run, 30 s apart. A: `--env RL_QWEN4_GROW=0`, B: `--env RL_QWEN4_GROW_LOG=1`, tags `a0 b0 a1 b1 a2 b2`.
   - `answer` and `turn2_text` identical in all six.
   - Median footprint of B at most **21.5** (estimate 21.2: 17.75 idle, 1.59 of state for 32768 positions, the scratch),
     of A about 25.96.
   - Two speeds, each judged alone by the rule below: the **prefill** tok/s of `requests[0].log` (the first number in
     brackets of that line) and the **decode** tok/s of `requests[0].turn2_log` (the second).
   - From B's `server.log`: the grow from 16384 to 32768, MiB copied and milliseconds. That line, not the tok/s, measures
     what a grow costs. Report it; it is a pause inside a request, not a speed claim.
2. *The state itself, bit for bit.* Three runs that store the state, in three empty directories (the server wants them to
   exist):

```bash
D="$DEV88_OUT/C2/state"; mkdir -p "$D/s0" "$D/s1" "$D/s2"
# the baseline command three times, each with --out "$DEV88_OUT/C2" and:
#   --tag s0 --server-arg=--state-dir "--server-arg=$D/s0" --env RL_QWEN4_GROW=0
#   --tag s1 --server-arg=--state-dir "--server-arg=$D/s1" --env RL_QWEN4_GROW=0
#   --tag s2 --server-arg=--state-dir "--server-arg=$D/s2"
cmp "$D"/s0/*.rlst "$D"/s1/*.rlst     # the control: silent
cmp "$D"/s0/*.rlst "$D"/s2/*.rlst     # the check: silent
rm -r "$D"
```

   Each stores one file of about 1.1 GiB at 21,504 tokens. If the control differs, the run is not repeatable to the bit:
   say so and drop this item, the model-free test stands.
3. *Full.* One run with `--tokens 118000 --tag full --env RL_QWEN4_GROW_LOG=1`: 128,421 tokens, all needles found,
   footprint at most 26.4 GiB (estimate: today's 26.15). Report the seven grows and their total time.
4. *Without `--mtp`, full.* Two runs with `--no-mtp --cache-mib 18432 --tokens 118000`, tags `n0` (`--env RL_QWEN4_GROW=0`) and
   `n1` (`--env RL_QWEN4_GROW_LOG=1`). The footprint of `n1` is at most 0.1 GiB above that of `n0`. The cache size must be
   given: the runner's own default without MTP is 17408, which leaves the block's experts out and hides the case.

**The speed rule.** Runs of one unchanged configuration differ by more than 2 %: dev87's four runs of this prompt at
131072 gave 743, 809, 948 and 951 tok/s of prefill and 72.3 to 73.4 of decode in the second turn. So:

| Median of B | Verdict |
| --- | --- |
| at most 2 % below A's | passed |
| lower than that | three more pairs (`a3 b3 a4 b4 a5 b5`), then judge all twelve runs: **a cost** only when B's median is below A's *minimum* and more than 2 % below A's median; otherwise "no measurable cost", passed |

**Keep** the default at 16384 when 1, 3, 4 and every check pass. If a speed ends as "a cost", or B's footprint is above
21.5, set the default to 0, keep the code and the tests, and report the numbers: the integrator decides.

**Traps**

- Copying only `g->position` rows loses the MTP block's: drafts and K/V steps write at the position and after it. The text
  stays the same, because a bad draft is rejected; only the acceptance falls. That is why the test compares the
  block's logits and why step 5 breaks the code on purpose.
- Without the drain the copy can miss rows the GPU has not written yet, in the same silent way. The K/V-only steps
  (`q4m_mtp_kv`) are the only work not waited for when a call returns.
- `long_check` grows at the default step (context 65,580), but it copies Metal's state into the reference, so a lost row
  would be lost on both sides. Only `grow_check` can see it.
- The 40-token fixtures and the server checks never pass 16384 positions. A green run without a small step says nothing
  about growth; the counters are there to refuse such a run.
- Forgetting the 32 or 33 spare rows gives reads past the end of masked rows: no wrong number, no error. The
  `state_bytes` assertion pins them.
- `RL_QWEN4_GROW_MAX` and `RL_QWEN4_GROW_FAIL` also apply to the allocation at open. Set them after the open in tests;
  in the environment of a server only `RL_QWEN4_GROW_MAX` makes sense, at the step's size or more.
- `mtp_used` must be set when a checkpoint is loaded, not only by a pass: a grow between the load and the first draft
  would otherwise drop the block's loaded rows. The reserve to 25 in `grow_once`'s second session is there for that.
- `newBufferWithLength` can succeed and the GPU still run out of memory later, as a command-buffer error (the Qwen3-Next
  pool did at 74 % of this Mac's memory, `redlite/planner.py`, `NATIVE_WORKING_SET_FRACTION`). C3 adds the budget.
- GPU errors, a hang, a panic report: stop, do not retry (`docs/WHAT_DID_NOT_WORK.md`, "Kernel panics in the GPU driver").

**Result page:** sections "How the state grows" (step, order, call sites, what a failure leaves), "Checks" (each
command with its last line; the two deliberate mistakes), "Memory" (the tables of items 1, 3 and 4), "The pause of a grow".
"Scope boundary": one machine, one model file, float32 K/V measured, `--kv f16` tested model-free only, no shrinking,
nothing said about 24 GiB. Entries for shared files, CHANGELOG: "`redlite-qwen4-server` and `redlite-qwen4` take memory
for the context in use, in steps of 16384 positions (`RL_QWEN4_GROW`, 0 = the whole context at start): at a 131072
context a 21,579-token prompt peaks at N GiB instead of 26.15 (M4 Max 48 GiB), outputs bit-identical." CLAUDE.md:
`RL_QWEN4_GROW=0|N ...   # dev88 A/B: the Qwen4 Metal state for the whole context at open / grown in steps of N positions (default 16384); RL_QWEN4_GROW_LOG=1 prints each grow, RL_QWEN4_GROW_MAX=N and RL_QWEN4_GROW_FAIL=K make one fail (tests); with a small N qwen4_metal_check.sh --long (1024) and qwen4_server_check.py (128, --state 1024) fail unless the state grew`.
WHAT_DID_NOT_WORK: the numbers, if the default ends at 0. FINDINGS and the README's memory lines: name the lines that say
26.15 GiB, the integrator changes them.

---

## C3: Server reserve, memory budget, launcher default context

**Outcome:** a request that needs a longer state gets it before the first token. When there is no memory, a prompt that
fits what is already allocated is still answered, a longer one gets a 400 that makes an agent client compact, and an
answer that runs out of room ends with `length` and keeps the conversation. `redlite serve --qwen4 --native` says what the
state costs now and when full.

Branch `dev88/context-default` from `main`, after C2, A8 and B2 are merged. If C2 ended with the default at 0, do not
start: report.

**Files**

| Modify | Line | Search for |
| --- | ---: | --- |
| `native/redlite_native_qwen4_server_cli.c` | 240 | `const uint32_t max_tokens = req->max_tokens < context` in `q4_generate` |
| | 304 | `while (ok && !fin) {` in `q4_generate` |
| `native/redmetal_qwen4.m` | | `static int q4m_grow(` (from C2) |
| `native/redlite_native_qwen4_metal_test.c` (test) | | `hook[][2]` in `grow_fail_check` (from C2) |
| `redlite/cli.py` | 624 to 645 | the comment `# dev86: redlite serve --qwen4 --native. Context:`, `QWEN4_NATIVE_CONTEXT = 131072`, `def qwen4_native_gib(` |
| | 696 | `need = qwen4_native_gib(context, cache, kv)` |
| `scripts/dev/qwen4_server_check.py` (test) | | `def state_check(args)`, `ap.add_argument("--state"` |
| `tests/test_qwen4.py` (test) | 227 | `def test_native_flag_reaches_the_dry_run_command_line` |

**Interfaces**

- Consumes: `rl_qwen4_metal_reserve` and `stats.state_positions` (C2); C0's rule 3 verdict; `RL_SERVER_CONTEXT_EXCEEDED`
  (`native/redlite_native_server.h`), which the core turns into HTTP 400 with code `context_length_exceeded` (OpenAI) or
  type `invalid_request_error` (Anthropic); A3's rule that every overflow message starts
  `prompt is too long: N tokens > M maximum; ` with N above M.
- Produces: `python3 scripts/dev/qwen4_server_check.py MODEL --ple TABLE --reserve [--mtp]`, last line
  `QWEN4 RESERVE CHECK: YES`; `QWEN4_NATIVE_STATE_STEP = 16384` in `redlite/cli.py`; the variable `RL_QWEN4_GROW_BUDGET_MIB`.

**Decisions**

- **Where the reserve goes:** in `q4_generate`, right after `max_tokens` is computed, before the sampler and before the block
  that starts `/* the state: extend it,`. Not later: that block resets the live state, and `q4_state_restore` deletes a
  checkpoint file whose load fails, so a shortage of memory there would delete a good file.
- **What it asks for:** first `needed + ahead` positions, `ahead = min(max_tokens, 4096)`. When there is no memory for that,
  `needed + 1`, which is there already when the prompt fits the capacity. Only when that fails too the answer is 400, and
  then the maximum it names is the capacity less one, A3's rule for the context. So a prompt that fits is never refused
  for the length of an answer it may not need, a compaction request included.

```c
    /* dev88: room for the prompt and the start of the answer before anything changes, so a request that finds no memory
     * leaves the live state, the mark and the stored checkpoints as they are */
    const uint32_t ahead = max_tokens < 4096u ? max_tokens : 4096u;
    int room = rl_qwen4_metal_reserve(c->m, (uint32_t)needed + ahead, error, cap);
    if (!room && strstr(error, "allocation failed")) room = rl_qwen4_metal_reserve(c->m, (uint32_t)needed + 1u, error, cap);
    if (!room) {
        free(ids);
        if (!strstr(error, "allocation failed")) { c->history_len = 0; c->mark_len = 0; return 0; }   /* a GPU error, not a shortage */
        rl_qwen4_metal_stats st;
        rl_qwen4_metal_get_stats(c->m, &st);
        *status = RL_SERVER_CONTEXT_EXCEEDED;
        snprintf(error, cap, "prompt is too long: %d tokens > %u maximum; this Mac has no memory for a longer state (start the "
                 "server with --kv f16 or a smaller --cache-mib)", needed, st.state_positions - 1u);
        return 0;
    }
    error[0] = '\0';
```

- **An answer that outgrows the reserve** (longer than 4096 tokens, or answered on the second try above) needs a grow in
  the decode loop. There a shortage must not be an error: an error in the middle of a 200 stream breaks the client, and
  `if (!ok) { c->history_len = 0;` makes the next request read the whole prompt again. So the loop asks for room before
  each pass, at its top, where the state holds exactly `history` and `u` is emitted but not fed. The call costs nothing
  when the room is there: `q4m_grow` returns on its first comparison.

```c
    while (ok && !fin) {
        /* dev88: room for this pass: the pending token and its drafts. No memory for it: the answer ends here as at the
         * context's end (finish_reason "length"); the state holds the history, so the next request goes on from it */
        if (!rl_qwen4_metal_reserve(c->m, rl_qwen4_metal_position(c->m) + (c->mtp ? (uint32_t)c->depth + 1u : 1u), error, cap)) {
            if (!strstr(error, "allocation failed")) { ok = 0; break; }
            fprintf(stderr, "[redlite-qwen4-server] answer ended at %u positions: %s\n", rl_qwen4_metal_position(c->m), error);
            error[0] = '\0';
            result->finish_length = 1;
            break;
        }
```

- **The budget**, in `q4m_grow` after the hook `RL_QWEN4_GROW_MAX` and before the drain, only for a grow (`g->state_cap` not
  0) and never at open: it fails with the same text when `dev.currentAllocatedSize` plus the bytes the grow adds is more
  than the budget. Without it the refusal would almost never fire, because an allocation succeeds and the GPU fails later.
  - The budget is `MIN(dev.recommendedMaxWorkingSetSize, 0.70 * NSProcessInfo.processInfo.physicalMemory)`: 33.6 GiB on
    this Mac. The first alone does not protect: it is 37.44 GiB here, and a run at 35.2 GiB ran out of GPU memory below it
    (`docs/WHAT_DID_NOT_WORK.md`, "`redlite gpu-limit` on 48 GiB Macs"). 0.70 is `NATIVE_WORKING_SET_FRACTION` of
    `redlite/planner.py`, the limit behind the launcher's warning; name it in the comment. By this page's estimates it lets
    131072 (about 29 GiB) and 196608 (32.5) fill up, and stops a float32 262144 (36) before its end.
  - The bytes the grow adds: over the attention layers and the MTP block, the new sizes by the formulas of C2 minus the
    lengths of the buffers there. If C0's rule 3 said "late", do not subtract: the old buffers still count.
  - `RL_QWEN4_GROW_BUDGET_MIB=N` replaces the budget (tests). The last number of the `RL_QWEN4_GROW_LOG` line becomes the
    budget in use instead of `recommendedMaxWorkingSetSize`.
- **The launcher.** After the line that starts `[redlite] native Qwen4 server:` it prints
  `[redlite] memory: about {now:.0f} GiB after a short conversation, about {need:.0f} GiB with the whole context in use (the state grows in steps of 16384 positions)`,
  where `now = qwen4_native_gib(min(context, QWEN4_NATIVE_STATE_STEP), cache, kv)`. `qwen4_native_gib` keeps its signature and its
  numbers: it describes a full state, and its fit at 65536 and 131072 still holds there. At 131072 with an 18432 MiB cache
  and float32 the line says 23 and 29. The warning above 70 % of the memory keeps describing the full context.
- The default context stays 131072. The larger default is the owner's decision (section 6 of the master page); this
  package only brings its measurement.

**Steps**

- [ ] 1. `tests/test_qwen4.py`, in `test_native_flag_reaches_the_dry_run_command_line`, next to the first assertions on `text`:

```python
        self.assertIn("memory: about 23 GiB after a short conversation, about 29 GiB with the whole context in use", text)
        self.assertIn("about 23 GiB after a short conversation, about 36 GiB with the whole context", dry_run(48, "--context", "262144"))
```

  Run `PYTHONPATH=. python3 -m unittest tests.test_qwen4 -v`: it fails. The old assertions stay, among them that the
  default dry run has no `warning` in it.
- [ ] 2. Implement the launcher's line and constant; bring the comment above `QWEN4_NATIVE_CONTEXT` and the docstring of
  `qwen4_native_gib` up to date (the state is allocated in steps; the function gives the full one). Tests pass, `ruff`
  passes. Commit `dev88: serve --qwen4 --native says what the state costs now and when full`.
- [ ] 3. `qwen4_server_check.py`: `--reserve` runs `reserve_check(args)` instead of the other checks. It sets
  `RL_QWEN4_GROW=256` and `RL_QWEN4_GROW_MAX=512` in `os.environ`, starts one server with `start()` (context 8192) and asks five
  things through `post()`, all greedy, thinking off, `max_tokens` 64 unless said. `COUNT` is
  `"Count from 1 to 2000, one number per line."`.

  | # | Messages | Expected |
  | --- | --- | --- |
  | 1 | `PROMPT` | 200, a text |
  | 2 | four copies of `tests/fixtures/long_context_prompt.txt` as one message | 400, `body["error"]["code"] == "context_length_exceeded"`, the message matches `^prompt is too long: (\d+) tokens > (\d+) maximum; this Mac has no memory for a longer state`, the first number above 512, the second 255 (the capacity of 256 less one) |
  | 3 | request 1, its answer, `FOLLOW_UP` | 200, `cached_tokens` above 0: the refused request did not touch the live state |
  | 4 | `COUNT`, `max_tokens` 6000 | 200: the prompt fits, prompt plus 4096 does not. `finish_reason` is `length`, and `prompt_tokens + completion_tokens` is 511 to 513: the answer grew the state once more and ended where the memory did |
  | 5 | `COUNT`, the assistant message `"1\n2\n3"`, `FOLLOW_UP` | 200, `cached_tokens` above 0: the mark outlived the cut answer |

  Then `stop()` with exit status 0. One `PASS` or `FAIL` line each, last line `QWEN4 RESERVE CHECK: YES` or `NO`. If request 1
  itself passes 256 positions, the second number of request 2 is 511: accept 255 or 511, nothing else.
  Build the server (`bash scripts/build_qwen4_server.sh`: a new branch has none, or C2's old one) and run the check on it:
  requests 2 and 4 fail (another status or text, an error in place of `length`).
- [ ] 4. The two changes in `q4_generate`. `bash scripts/build_qwen4_server.sh`, then
  `$GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --reserve --mtp`: `YES`; the same with `--mtp-depth 2`
  and without `--mtp`. All server tests: `PYTHONPATH=. python3 -m unittest discover -s tests -p 'test_native_server*.py'`
  ends `OK`. Commit `dev88: the Qwen4 server makes room before it generates, or answers 400`.
- [ ] 5. The budget, test first: one more row in the table of `grow_fail_check`, `{"RL_QWEN4_GROW_BUDGET_MIB", "1"}` (the test's
  session holds more than 1 MiB of buffers). Fast loop: it fails, because the prefill of 8 succeeds. Implement the budget:
  the fast loop is green, so a refused budget leaves position and capacity as they were and the session goes on. Then
  `bash scripts/build_qwen4_server.sh` (the fast loop does not build it), and `--reserve --mtp` again `YES`. Commit
  `dev88: a state never grows past what the GPU may hold`.
- [ ] 6. One run at the default context, full, with step 5's server: C2's item 3 again, `--tag full --out "$DEV88_OUT/C3"`.
  It must not be refused, and the log must show one grow to 131072 at the start of the request instead of seven. Read "N of M GiB of GPU memory allocated" on that line: M is 33.6,
  N about 29 (estimate). If N is within 1 GiB of M, the budget is too tight for the default: take the budget commit back
  (`git revert`), report the two numbers and leave the rest of C3 as it is.
- [ ] 7. `$GPU scripts/dev/local_ci.sh`, then the three real-model checks with C2's steps.
- [ ] 8. The measurement below, the result page, commit `dev88: result page, reserve and budget`.

**Acceptance**

- `QWEN4 RESERVE CHECK: YES`; the three real-model checks as in C2; `LOCAL CI: PASS`; `make test` passes.
- After `bash scripts/build_qwen4_server.sh`,
  `REDLITE_MODELS="$REDLITE_MAIN/models" ./bin/redlite serve --qwen4 "$MODEL" --native --dry-run` prints the memory line with 23
  and 29 and no warning on 48 GiB. Without `REDLITE_MODELS` a worktree has no models folder to lend the n-gram table, and
  the launcher stops with "has no second part".

**Measurement**, for the owner's decision: one run with the server of step 5, the baseline command with
`--context 196608 --tokens 174000 --tag f32_196608 --out "$DEV88_OUT/C3" --env RL_QWEN4_GROW_LOG=1`. That is float32 K/V with
`--mtp` and 193,864 tokens. Report: found needles, `max_footprint_gib` (estimate 29.5 GiB, 32.5 with the dense weights, 68 %
of the memory), peak wired, swap growth, time to read the prompt, second-turn tok/s.

Two refusals are answers too ("does not fit"); do not work around them. The runner's guard kills the server above 31 GiB or
1 GiB of swap growth: do not raise the limit. The budget answers HTTP 400 (in the record's `error`): do not set
`RL_QWEN4_GROW_BUDGET_MIB`.

No context is recommended from one run. The page puts the numbers next to 131072 and to `--kv f16 --context 262144`
(27.39 GiB, `docs/REDLITE_DEV87_KV16.md`) and stops there.

**Traps**

- B1 can close and reopen the model between requests. The reserve must use `c->m` after B1's code has made sure the model
  is loaded; if B1 put that check in `q4_generate`, the reserve comes after it.
- `max_tokens` is what the client sends, and agent clients send 32000 and more. Reserving all of it would allocate 32K
  positions for a two-word answer. Hence 4096.
- The message must start with `prompt is too long`: Claude Code compacts on that wording (A3). Nothing before it, and N must
  be above M: a failed `needed + 1` means `needed >= state_positions`, which is above `state_positions - 1`.
- The check in the decode loop goes at its top and nowhere else. After the block's first draft or a verify pass the state is
  ahead of `history`, and ending there would leave rows the next request takes for its own.
- `currentAllocatedSize` counts this process only. Other programs' memory does not enter the budget, so the message does not
  ask the user to close any.
- Not every failure of the reserve is a shortage: a failed K/V step of the block is a GPU error, and a 400 would send the
  client into a compaction that changes nothing.
- `RL_QWEN4_GROW=0` makes the launcher's first number wrong. It is a development switch; the launcher does not look at it.
- `redlite/cli.py` was changed by B3 and B2 before you: search for the strings, do not trust the line numbers.

**Result page:** sections "Room before the first token", "When an answer runs out of room", "The budget" (its formula, the two
numbers of step 6; the refusal is tested model-free with a budget of 1 MiB, no real run reached 33.6 GiB: say so) and
"196608 positions" (the run, for the owner). Scope boundary: the default context is unchanged.

Entries for shared files, CHANGELOG: "`redlite-qwen4-server` makes room for a request before it starts and answers 400
`context_length_exceeded` when the prompt has no room; an answer that finds no more memory ends with `length` and the
conversation stays; the state never grows past 70 % of the Mac's memory or Metal's own limit; `redlite serve --qwen4
--native` prints what the state costs now and when full." CLAUDE.md: the `--reserve` check and `RL_QWEN4_GROW_BUDGET_MIB`.
ROADMAP: the owner's question on a default above 131072, with the measured numbers.
