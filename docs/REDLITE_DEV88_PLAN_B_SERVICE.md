# dev88 track B: an always-on local endpoint

> **For the implementer:** read sections 4 and 5 of [REDLITE_DEV88_PLAN.md](REDLITE_DEV88_PLAN.md) first, then this
> page up to "B1", then only your work package. Line numbers are those of commit `ee851cb` (release 0.11.0); after an
> earlier package has moved them, search for the quoted string.

**Goal:** a Mac that runs Red Lite's Qwen4 server from login on, gives the memory back when nobody uses it, and never
loads the model twice for one port.

**Architecture:** the server core (`native/redlite_native_server.c`) has one worker thread, the only one that touches
the model; it gets an idle timer and two backend callbacks, `unload` and `load`. The native server takes its port
before it loads the model, so whoever comes second fails in milliseconds. `redlite service` writes a per-user
LaunchAgent whose program is the engine command `redlite serve --qwen4` would run, so launchd, not Python, is the
server's parent. The launcher and `redlite delegate` learn to pass the option on, to look at the port before loading,
and to stop what they started.

**Order.** B3, then B4 on `dev88/service` (first wave, Python only). B1 on `dev88/idle-unload` after the first wave is
merged: it needs track A's code, C1 and C2 have changed `native/redmetal_qwen4.m` before it, and B3 has created the
result page. B2 on `dev88/launcher` after B1, B3 and E1 are merged.

Short names: **S.c** / **S.h** = `native/redlite_native_server.c` / `.h`, **Q4** =
`native/redlite_native_qwen4_server_cli.c`, **Q3** = `native/redlite_native_server_cli.c`, **FAKE** =
`native/redlite_native_server_fake.c`.

## Files

| File | Package | What it is responsible for |
| --- | --- | --- |
| `native/redlite_native_server.h`, `.c` | B1 | `load` / `unload` callbacks, the idle timer, the reload before a job; `rl_server_bind`, the port apart from serving |
| `native/redlite_native_server_fake.c` | B1 | fake callbacks with counters, delays and failures |
| `native/redlite_native_qwen4_server_cli.c` | B1 | `--idle-unload`, closing and reopening the Metal model, the port before the model |
| `native/redmetal_qwen4.m` | B1 | one check in `rl_qwen4_metal_open`: a model the GPU cannot hold is a failed open |
| `scripts/build_qwen4_server.sh` | B1 | checks that a port that cannot be taken is reported before the model is opened |
| `native/redlite_native_server_cli.c` | B1 | refuses `--idle-unload` |
| `native/redlite_native_qwen4_metal_test.c` | B1 | `cycle_check`: close and reopen in one process, no model file |
| `tests/test_native_server_idle.py` | B1 | create: idle unload against the fake backend |
| `scripts/dev/qwen4_server_check.py` | B1 | `--unload`: the real-model cycles |
| `redlite/service.py` | B3 | create: plist, launchctl, port check, the five actions |
| `tests/test_service.py` | B3 | create: the service with a fake `launchctl` |
| `redlite/cli.py` | B3, B4, B2 | `redlite service`, `setup-pi --base-url`, `serve` and `delegate` changes |
| `redlite/worker.py` | B3, B2 | `ensure_server` waits for the service; lock, identity, stopping |
| `redlite/runner.py`, `redlite/planner.py` | B2 | the option, SIGTERM forwarding; the native default build |
| `tests/test_cli.py` | B4 | `--base-url` |
| `tests/test_qwen4.py`, `tests/test_worker.py`, `tests/test_runner.py` | B3, B2 | launcher, delegate, signals |
| `docs/REDLITE_DEV86_SUBAGENT.md` | B3, B4, B2 | how to stop the service; the Tailscale recipe; what `--idle-unload` does with `--native` |
| `integrations/claude-code/redlite-worker/SKILL.md` | B2 | one bullet |
| `docs/REDLITE_DEV88_SERVICE.md` | all | create in B3: the track's result page |

## Track constraints

- `GET /health` keeps `"status":"ok"` while the model is unloaded, loading or failing to load. `redlite delegate`
  starts a second server when that is missing.
- `--idle-unload SECONDS`: an integer; the native server takes 0 = never, the default; the launcher refuses 0
  (`_idle_seconds`, cli.py:885).
- Only the worker thread calls `load`, `unload` and `generate`. The accepting thread never waits for them.
- Without `--idle-unload` the server behaves as before (same outputs, same waits, no new wake-ups), except that
  `redlite-qwen4-server` takes its port before it loads the model.
- The API key never enters a plist, a log, a command line or a test's output: only the key file's path does.
- Tests run on Linux too (the hosted Linux job): a fake `launchctl`, no `footprint`, no Metal.
- **No implementer runs `launchctl enable`, `bootstrap`, `bootout`, `kickstart`, or `redlite service install`
  without `--dry-run`, on any real Mac.** The service is tested with a fake `launchctl` and a temporary `HOME`. The hand tests
  at the end of B3 are the owner's.
- `redlite/` stays on the standard library, Python 3.10.

## Commands of this track

From the root of the worktree. The variables of the master's section 4 are set, on the development Mac, by `env.sh` in
`.deps/dev88/` of the **main checkout** (a worktree has no `.deps/`), which this finds from any worktree:
`. "$(git worktree list --porcelain | sed -n '1s/^worktree //p')/.deps/dev88/env.sh"`.

CPU only, the edit and test loops (seconds, no build step: the server tests compile the fake server themselves):

```bash
PYTHONPATH=. python3 -m unittest tests.test_service -v                                              # B3
PYTHONPATH=. python3 -m unittest tests.test_cli.SetupPiTests -v                                     # B4
PYTHONPATH=. python3 -m unittest tests.test_qwen4 tests.test_worker tests.test_runner -v            # B2
PYTHONPATH=. python3 -m unittest discover -s tests -p 'test_native_server_idle.py' -v               # B1
PYTHONPATH=. python3 -m unittest discover -s tests -p 'test_native_server*.py'                      # B1, all server tests
bash scripts/build_server.sh && bash scripts/build_qwen4_server.sh   # compile, --selftest, --help: no Metal test
ruff check redlite tests --select E9,F63,F7,F82 && make test         # before handing over any branch
```

Metal, only through the lock, in the background, output to a file (`mkdir -p "$DEV88_OUT/B1"` first):

```bash
$GPU bash scripts/build_qwen4_metal.sh   > "$DEV88_OUT/B1/metal_test.log" 2>&1   # the model-free suite, twice
$GPU scripts/dev/local_ci.sh             > "$DEV88_OUT/B1/local_ci.log" 2>&1     # last line: LOCAL CI: PASS
$GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --mtp --mtp-depth 2 --mtp-pmin1 0.7 --unload \
                                         > "$DEV88_OUT/B1/unload.log" 2>&1       # real model, once
```

A launcher `--dry-run` that must find a real model and the native binary runs like this (a worktree has neither):

```bash
REDLITE_MODELS="$REDLITE_MAIN/models" PATH="$REDLITE_MAIN/.deps/redmetal:$PATH" ./bin/redlite serve --qwen4 ... --dry-run
```

## Review focus

The five conditions most likely to hurt a real user, and the test that pins each:

1. A streaming request that arrives while the model is away: pinged while it loads, answered, `/health` still ok:
   `test_a_stream_that_arrives_while_unloaded_is_pinged_and_answered` (B1).
2. A generation longer than the idle time, with another request waiting: nothing may be unloaded under it:
   `test_no_unload_while_a_request_runs_or_waits` (B1).
3. A reload that fails because another program has the memory: a clean error, and the next request tries again. The
   core's half: `test_a_failed_load_is_an_error_and_the_next_request_tries_again` (B1). The backend's half, noticing it,
   is the check of the first command buffer in `rl_qwen4_metal_open` (B1, step 10): no test without a model reaches it.
4. A port that another program took between two logins: launchd starts the server again once a minute, and each try must
   end before the model is loaded: `test_the_port_is_taken_before_the_model_loads` and the last check of
   `scripts/build_qwen4_server.sh` (B1); at install time `test_a_busy_port_is_refused_before_anything_is_written` (B3).
5. Two callers that want a server on one port, the first still loading: the model must be loaded once:
   `test_an_installed_service_is_waited_for` and `test_a_port_held_by_a_loading_server_is_busy` (B3),
   `test_a_second_delegate_waits_for_the_first_ones_server` and `test_a_server_somebody_else_loads_is_waited_for` (B2).

---

## B1. Idle unload in `redlite-qwen4-server`

**Outcome.** With `--idle-unload 900` the server gives its memory back after 15 quiet minutes and answers the next
request after reloading, going on from the conversation it had saved on disk.

**Files**
- Modify S.h: `rl_server_backend` (106, `int tool_format;`), `rl_server_config` (`uint32_t workers;`), a declaration
  before `rl_server_run`.
- Modify S.c: `chat_queue` (`uint32_t running;     /* workers inside a generation */`), `chat_worker` (2369),
  `rl_server_config_default` (2513), `rl_server_run` (2529), the `/health` answer in `handle_connection` (A5's
  `"loaded":true`).
- Modify FAKE: `fake_ctx` (36), `fake_generate` (59), options and `--help` (147 to 168), the initialiser (175).
- Modify Q4: `q4srv` (72), after `prefill_stored` (201), `usage()` (424, `--threads N`), the option chain (478),
  before `rl_gguf_model_open` (513), the open sequence in `main` (528 to 532), the initialiser (595).
- Modify `native/redmetal_qwen4.m`: `rl_qwen4_metal_open`, after `[warm waitUntilCompleted];` (1714).
- Modify `scripts/build_qwen4_server.sh`: after the `--help` line.
- Modify Q3: the option loop (`if (strcmp(argv[i], "--lookup") == 0)`).
- Modify `native/redlite_native_qwen4_metal_test.c`: a function after `state_check` (544), its call in `suite()`
  (`idx_check(path, &head256)`).
- Modify `scripts/dev/qwen4_server_check.py`: a function after `state_check`, options in `main`.
- Create `tests/test_native_server_idle.py`.

**Interfaces**
- Consumes from track A (search for the names on the merged code; if one is missing, stop and report):
  - A5: `rl_server_backend.context` and `.version`, copied from the options at start and never read through `c.info`;
    the three initialisers with **named** fields; `/health` as
    `{"status":"ok","version":V,"model":ID,"context":N,"loaded":true,"queued":Q,"running":B}`, read under `q->mu`.
  - A6: `count_tokens` on the accepting thread. In Q4 it uses `c->tk` only, never `c->m` or `c->info`.
  - A7: `write_timeout_s`. Without it a client that stops reading would hold the worker, and the timer never runs.
  - A1, A4: from `tests/test_native_server_clients.py` the constants `CHAT`, `MESSAGES`, `PINGS` and
    `ClientTests.body`, `.post`, `.open`, `.log`, `.P1`, `.TURN2`.
- Consumes: `rl_qwen4_open`, `rl_qwen4_get_info`, `rl_qwen4_close`, `rl_qwen4_metal_open` / `_close` / `_get_stats` /
  `_position` / `_rewind` (`native/redlite_native_qwen4.h`); in Q4 `q4_state_store(q4srv *, const uint32_t *ids, uint32_t n)`.
- Produces, appended to `rl_server_backend` after `count_tokens`:

```c
    /* dev88: rl_server_config.idle_unload_s. Both are called on the worker thread, never beside generate. NULL: the
     * backend cannot unload. load returns 1, or 0 with error set and nothing left open (it is called again for the next
     * request). After unload, count_tokens must still work. */
    int (*load)(void *ctx, char *error, size_t error_cap);
    void (*unload)(void *ctx);
```

- Produces, appended to `rl_server_config`:
  `uint32_t idle_unload_s;     /* dev88: unload the model after this many seconds without a request (default 0: never) */`
  and `int listen_fd;     /* dev88: a socket of rl_server_bind, closed by rl_server_run; -1 (default): rl_server_run binds itself */`.
- Produces in S.h:

```c
/* dev88: takes cfg->host:cfg->port without answering on it yet (bind, no listen), for a server that loads its model
 * between this and rl_server_run. Returns the socket for cfg->listen_fd, or -1 with error set. */
int rl_server_bind(const rl_server_config *cfg, char *error, size_t error_cap);
```

- Produces: `redlite-qwen4-server --idle-unload N`; `/health` with `"loaded":false`. B2 uses both. C3 calls
  `rl_qwen4_metal_reserve` inside `q4_generate`: the core guarantees that `c->m` is open there.

**Decisions**
- The timer starts when the server starts and again when a request ends. Only generation requests count: `/health`,
  `/v1/models` and `count_tokens` neither load the model nor restart the timer.
- `loaded` turns false **before** `unload` is called, and true only after `load` has returned 1.
- **The job stays in the queue while its model loads.** `ping_queued` (2356) pings every queued streaming job from the
  accepting thread; a job taken out of the queue would hear nothing until the load ends.
- A failed load answers that one request: 500 with `the model could not be loaded: WHY` (`sse_error` when its headers
  went out with a ping, else `send_api_error`). The server stays up, unloaded; the next request tries again.
- A client that left before the load starts loads nothing.
- With `idle_unload_s` above 0 (and only then: `redlite-server` has no callbacks and must still start), `rl_server_run`
  first of all returns 0 with an error: `this backend cannot unload its model` when a callback is NULL,
  `--idle-unload needs one worker` when `workers` is above 1.
- Log lines on stderr, exact: `[redlite-server] model unloaded after %u s without a request (%u since start)`,
  `[redlite-server] model loaded again in %.0f ms`, `[redlite-server] model load failed: %s`. The count is there because
  no one has measured what many load cycles do to this macOS (Traps).
- **The port is taken before the model is opened.** Q4 calls `rl_server_bind` after the key file is read and before
  `rl_gguf_model_open`; when it fails it prints `server failed: cannot listen on H:P: WHY` and returns 1. The socket does
  not listen until `rl_server_run`, so `/health` still answers only when the model is loaded. On macOS a connection to
  such a port is not refused, it waits (checked on macOS 27.3.1), so a probe needs a timeout; `server_ok` has one of
  3 s. llama-server also binds before it loads. `redlite-server` and its load are not changed.
- **A model the GPU cannot hold is a failed load.** The first command buffer after the preload is the one that makes
  the experts resident, and today its status is not read, so the open succeeds and the requests fail. A load that only
  pushes the Mac into swap is not noticed: say so in the scope boundary.
- Q4 at `unload`: with `--state-dir`, the held history is written first, then the state goes back to the mark (the end
  of the last prompt) and that is written. The mark is written last because the store deletes the least recently used
  file first, and the mark is the one an agent's next request always extends. When the two files together exceed
  `--state-max-mib` only the mark is written: the history would be deleted by the very next commit. Then
  `rl_qwen4_metal_close`, **then** `rl_qwen4_close`. The GGUF directory `g`, the tokenizer, the host buffers, `model_tag`
  and the MTP choices stay.
- Q4 at `load`: the same function opens the model at start and after an unload, so there is one open path. After a
  reload the MTP block must be there again when it was in use: the server does not switch drafts off in the middle.
- A model file replaced while it was unloaded is refused (size or modification time of MODEL or `--ple`):
  `a model file changed on disk since this server started: restart it`. The checkpoints on disk belong to the old file.
- Without `--state-dir` the conversation is lost at an unload and the next turn reads its whole prompt. Say so in
  `usage()`.
- `redlite-server` (Qwen3-Next) refuses the option with exit code 2 before it opens anything:
  `--idle-unload: redlite-server keeps its model loaded; redlite-qwen4-server has this option`.

**Steps**

- [ ] 1. Create `tests/test_native_server_idle.py`:

```python
"""dev88: --idle-unload of the native server core, against the fake backend (no model).

The fake writes "[fake] unload N" and "[fake] load N" to stderr, and its generate fails when the model is not loaded.
The real model: scripts/dev/qwen4_server_check.py --unload (docs/REDLITE_DEV88_SERVICE.md).
"""
from __future__ import annotations

import json
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest

from test_native_server import FakeServer, _compiler, fake_binary
import test_native_server_clients as clients   # the module, not its class: its tests must not run twice
from test_native_server_clients import CHAT, MESSAGES, PINGS


@unittest.skipUnless(_compiler(), "no C compiler available")
class IdleUnloadTests(unittest.TestCase):
    body, post, open, log = (clients.ClientTests.body, clients.ClientTests.post, clients.ClientTests.open, clients.ClientTests.log)

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary = fake_binary(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def server(self, *args) -> FakeServer:
        srv = FakeServer(self.binary, "--idle-unload", "1", "--ping-ms", "100", *args)
        self.addCleanup(srv.stop)
        return srv

    def health(self, srv) -> dict:
        return json.loads(srv.request("GET", "/health")[1])

    def wait_unloaded(self, srv) -> None:
        deadline = time.monotonic() + 8
        while self.health(srv)["loaded"]:
            self.assertLess(time.monotonic(), deadline, "the model is still loaded")
            time.sleep(0.05)

    def read_all(self, sock) -> str:
        data = b""
        while chunk := sock.recv(4096):
            data += chunk
        return data.decode()

    def echo(self, srv, content="hi", **extra) -> dict:
        resp, data = self.post(srv, CHAT, content, **extra)
        self.assertEqual(resp.status, 200, data)
        return json.loads(data)

    def test_unloads_after_the_idle_time_and_loads_for_the_next_request(self):
        srv = self.server()
        self.assertTrue(self.health(srv)["loaded"])
        self.echo(srv)
        self.wait_unloaded(srv)
        self.assertEqual(srv.request("GET", "/v1/models")[0].status, 200)
        self.assertEqual(self.post(srv, MESSAGES + "/count_tokens", "hi")[0].status, 200)
        time.sleep(0.3)
        health = self.health(srv)
        self.assertEqual((health["status"], health["loaded"], health["running"]), ("ok", False, False))   # nothing of this loads it
        out = self.echo(srv, messages=clients.ClientTests.TURN2)   # extends the first turn, whose state went with the model
        self.assertEqual(out["choices"][0]["message"]["content"], "Echo: next")
        self.assertEqual(out["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertTrue(self.health(srv)["loaded"])
        log = self.log(srv)
        self.assertEqual((log.count("[fake] unload "), log.count("[fake] load ")), (1, 1), log)
        self.assertIn("[redlite-server] model unloaded after 1 s without a request", log)
        self.assertRegex(log, r"\[redlite-server\] model loaded again in \d+ ms")

    def test_unloads_when_no_request_ever_came(self):
        self.wait_unloaded(self.server())

    def test_never_without_the_option(self):
        srv = FakeServer(self.binary)
        self.addCleanup(srv.stop)
        time.sleep(1.6)
        self.assertTrue(self.health(srv)["loaded"])

    def test_no_unload_while_a_request_runs_or_waits(self):
        srv = self.server("--prefill-ms", "1500")
        self.open(srv, CHAT, "one")
        last = self.open(srv, CHAT, "two")
        last.setblocking(False)
        answered, deadline = False, time.monotonic() + 15
        while not answered:   # about 3 s, the idle time is 1 s
            self.assertLess(time.monotonic(), deadline, "no answer")
            self.assertTrue(self.health(srv)["loaded"])
            time.sleep(0.05)
            try:
                answered = bool(last.recv(1))
            except BlockingIOError:
                pass
        self.assertNotIn("[fake] unload", self.log(srv))

    def test_a_stream_that_arrives_while_unloaded_is_pinged_and_answered(self):
        srv = self.server("--load-ms", "600")
        for path in (CHAT, MESSAGES):
            self.wait_unloaded(srv)
            time.sleep(0.7)   # the unload itself takes 600 ms
            sock = self.open(srv, path, "hi", stream=True)
            early = b""
            while PINGS[path].encode() not in early:
                early += sock.recv(4096)
            health = self.health(srv)
            self.assertEqual((health["status"], health["loaded"], health["queued"]), ("ok", False, 1))
            text = early.decode() + self.read_all(sock)
            self.assertEqual(text.count("HTTP/1.1 200"), 1, text)
            self.assertNotIn("error", text)
            self.assertTrue(text.endswith("data: [DONE]\n\n" if path == CHAT else 'data: {"type":"message_stop"}\n\n'), text)

    def test_a_request_during_the_unload_is_answered_after_a_load(self):
        srv = self.server("--load-ms", "600")
        self.wait_unloaded(srv)   # true as soon as the unload starts
        t0 = time.monotonic()
        self.echo(srv)
        self.assertGreater(time.monotonic() - t0, 1.0)   # the rest of the unload, then the load
        log = self.log(srv)
        self.assertLess(log.index("[fake] unload 1"), log.index("[fake] load 1"))

    def test_a_failed_load_is_an_error_and_the_next_request_tries_again(self):
        srv = self.server("--load-ms", "800", "--fail-loads", "3")   # longer than the accept loop's 250 ms: a ping goes out first
        why = "the model could not be loaded: [fake] no memory"
        self.wait_unloaded(srv)
        resp, data = self.post(srv, CHAT, "hi")
        self.assertEqual((resp.status, json.loads(data)["error"]["message"], json.loads(data)["error"]["type"]), (500, why, "server_error"))
        resp, data = self.post(srv, MESSAGES, "hi")
        self.assertEqual((resp.status, json.loads(data)["error"]), (500, {"type": "api_error", "message": why}))
        text = self.read_all(self.open(srv, CHAT, "hi", stream=True))   # its headers went out with the first ping
        self.assertIn("HTTP/1.1 200", text)
        self.assertIn(why, text)
        health = self.health(srv)
        self.assertEqual((health["status"], health["loaded"]), ("ok", False))
        self.echo(srv)
        self.assertTrue(self.health(srv)["loaded"])
        log = self.log(srv)
        self.assertEqual((log.count("[redlite-server] model load failed: [fake] no memory"), log.count("[fake] load ")), (3, 4), log)

    def test_a_client_that_left_loads_nothing(self):
        srv = self.server("--load-ms", "600")
        self.wait_unloaded(srv)
        self.open(srv, CHAT, "hi").close()   # sent and gone during the unload
        time.sleep(1.0)
        self.assertFalse(self.health(srv)["loaded"])
        log = self.log(srv)
        self.assertIn("client closed the connection while queued", log)
        self.assertNotIn("[fake] load ", log)

    def test_sigint_and_sigterm_while_unloaded(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            srv = self.server()
            self.wait_unloaded(srv)
            srv.proc.send_signal(sig)
            self.assertEqual(srv.proc.wait(timeout=5), 0)
            self.assertIn("shut down cleanly", srv.proc.stderr.read())

    def test_two_workers_are_refused(self):
        out = subprocess.run([str(self.binary), "--port", "0", "--idle-unload", "1", "--workers", "2"], capture_output=True, text=True, timeout=10)
        self.assertEqual((out.returncode, out.stdout), (1, ""))
        self.assertIn("--idle-unload needs one worker", out.stderr)


if __name__ == "__main__":
    unittest.main()
```

- [ ] 2. Run it. Expected: every test but `test_never_without_the_option` fails, with
  `server did not start: '' unknown option --idle-unload`.
- [ ] 3. S.h: the two callbacks and the config field. FAKE: `fake_ctx` gains `int loaded; unsigned loads, unloads,
  load_ms, fail_loads;` (`loaded` set to 1 in `main`); options `--idle-unload S` (`cfg.idle_unload_s`), `--load-ms N`
  (the time a load takes, and an unload) and `--fail-loads N` (the first N loads fail), all in the `--help` line.
  `fake_load` counts, prints `[fake] load N`, sleeps, then fails with `[fake] no memory` while `fail_loads` is above 0.
  `fake_unload` prints `[fake] unload N`, sleeps, frees `state` and sets `state_len` to 0 under `f->mu`. `fake_generate`
  begins with: not `loaded`, error `generate called with no model loaded`, return 0. Initialiser:
  `.load = fake_load, .unload = fake_unload`.
- [ ] 4. S.c: `chat_queue` gains `int loaded; double idle_since; uint32_t idle_unload_s;`. In `rl_server_run` make the
  two refusals first (both only when `cfg->idle_unload_s` is above 0), and set `q.loaded = 1; q.idle_since = mono_ms();
  q.idle_unload_s = cfg->idle_unload_s;` before the worker threads start. In the `/health` answer the literal
  becomes `q->loaded ? "true" : "false"`. Replace the part of `chat_worker` up to where the job is taken out, and add one branch (the rest of the function stays):

```c
/* waits on the queue for at most ms (CLOCK_REALTIME, the only clock pthread_cond_timedwait has on macOS: a clock change
 * makes a wait shorter or longer once, so the caller looks at mono_ms() again) */
static void queue_wait_ms(chat_queue *q, double ms) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_nsec += (long)(ms * 1e6) + 1;
    ts.tv_sec += ts.tv_nsec / 1000000000L;
    ts.tv_nsec %= 1000000000L;
    pthread_cond_timedwait(&q->cv, &q->mu, &ts);
}

static void *chat_worker(void *user) {
    chat_queue *q = (chat_queue *)user;
    const rl_server_backend *be = q->backend;
    uint32_t unloads = 0;
    for (;;) {
        char why[512] = "";
        pthread_mutex_lock(&q->mu);
        while (!q->head && !q->closing) {
            if (!q->idle_unload_s || !q->loaded) { pthread_cond_wait(&q->cv, &q->mu); continue; }
            const double left = q->idle_since + q->idle_unload_s * 1000.0 - mono_ms();
            if (left > 0.0) { queue_wait_ms(q, left < 1000.0 ? left : 1000.0); continue; }
            q->loaded = 0;   /* /health says so from here; a request that arrives now waits in the queue */
            pthread_mutex_unlock(&q->mu);
            be->unload(be->ctx);
            fprintf(stderr, "[redlite-server] model unloaded after %u s without a request (%u since start)\n", q->idle_unload_s, ++unloads);
            pthread_mutex_lock(&q->mu);
        }
        chat_job *job = q->head;
        if (!job) { pthread_mutex_unlock(&q->mu); break; }
        if (!q->loaded && !(q->stop && *q->stop) && !job->sink.client_gone && !client_closed(job->fd)) {
            /* the job stays at the head meanwhile (one worker: nobody else takes it), so ping_queued reaches its client */
            pthread_mutex_unlock(&q->mu);
            const double t0 = mono_ms();
            const int ok = be->load(be->ctx, why, sizeof(why));
            if (ok) fprintf(stderr, "[redlite-server] model loaded again in %.0f ms\n", mono_ms() - t0);
            else fprintf(stderr, "[redlite-server] model load failed: %s\n", why);
            pthread_mutex_lock(&q->mu);
            q->loaded = ok;
        }
        const int loaded = q->loaded;
        /* ... as before: q->head = job->next; tail, waiting, running; unlock; stopping; the client left while queued ... */
        } else if (!loaded) {   /* after the "client closed" branch, before run_chat */
            char msg[640];
            snprintf(msg, sizeof(msg), "the model could not be loaded: %s", why);
            if (job->sink.headers_sent) sse_error(&job->sink, 500, msg);
            else send_api_error(job->fd, 500, msg, job->req.anthropic);
            rl_chat_request_free(&job->req);
        } else {
```

  At the end of the loop, next to `q->running--;` and under the same lock: `q->idle_since = mono_ms();`.
- [ ] 5. Run the new file three times, then all server tests. Expected: `OK` each time. Commit:
  `dev88: the server core unloads an idle model and loads it for the next request`.
- [ ] 6. The port before the model. Add to the new test file (`import socket, sys` at its top) and see it fail
  (`unknown option --start-ms`):

```python
    def test_the_port_is_taken_before_the_model_loads(self):
        """--start-ms: the time between rl_server_bind and rl_server_run, where redlite-qwen4-server loads its model."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cmd = [str(self.binary), "--port", str(port), "--start-ms", "2000"]
        first = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(first.communicate)
        self.addCleanup(first.kill)   # runs before communicate
        if sys.platform == "darwin":
            time.sleep(0.5)           # bound, not listening yet
        else:
            first.stdout.readline()   # Linux lets a second SO_REUSEADDR socket bind until the first one listens
        t0 = time.monotonic()
        second = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        self.assertEqual((second.returncode, second.stdout), (1, ""))
        self.assertIn(f"cannot listen on 127.0.0.1:{port}", second.stderr)
        self.assertLess(time.monotonic() - t0, 1.5)   # it did not wait for its own load
        if sys.platform == "darwin":
            self.assertIn(f":{port} ", first.stdout.readline())   # the first one goes on and serves
```

  Then:
  - S.c: the part of `rl_server_run` from `getaddrinfo` to the `cannot listen` error moves into `rl_server_bind`, without
    `listen`. `rl_server_config_default` sets `listen_fd` to -1. `rl_server_run` uses `cfg->listen_fd`, or calls
    `rl_server_bind` when it is negative, then `listen(lfd, 64)`; a failed `listen` gives the same `cannot listen on
    %s:%u: %s` (on Linux that is where a busy port can show). It closes the socket on every return, the two refusals of
    step 4 included.
  - FAKE: `--start-ms N`, in `--help` too. `main` calls `rl_server_bind`, on failure prints `server failed: %s` and
    returns 1, sleeps N, then runs.
  - Q4: the same call at the place Decisions name, with the model's load where the fake sleeps.
  - `scripts/build_qwen4_server.sh`, after the `--help` line (192.0.2.1 is a documentation address no machine has, so
    the bind fails):

```bash
# dev88: the port is taken before the model is opened, so a login service that finds it busy fails in milliseconds
out="$("$OUT/redlite-qwen4-server" /nonexistent --host 192.0.2.1 2>&1 || true)"
[[ "$out" == *"cannot listen on 192.0.2.1:8080"* ]] || { echo "redlite-qwen4-server opens the model before the port: $out"; exit 1; }
```

  Run all server tests and `bash scripts/build_qwen4_server.sh` (last line `Built ...`). Commit:
  `dev88: redlite-qwen4-server takes its port before it loads the model`.
- [ ] 7. Q3: right after the `--lookup` line, `--idle-unload` prints the message of Decisions and returns 2. Then
  `bash scripts/build_server.sh`, and `.deps/redmetal/redlite-server x --idle-unload 5; echo $?` prints the message
  and `2`. Commit: `dev88: redlite-server refuses --idle-unload`.
- [ ] 8. `native/redlite_native_qwen4_metal_test.c`: add
  `static int cycle_check(const char *path, const rl_qwen4_fixture *fx)` after `state_check`, with a comment that it is
  what `redlite-qwen4-server --idle-unload` does. Ids are `test_token(i)`, context `STEPS`, cache 64 MiB. Session R,
  never closed: prefill 13 ids, then three blocks of 5; keep the logits row of each block in `ref[3][VOCAB]`. Close it.
  Session C: open, prefill 13; three times: `rl_qwen4_metal_state_save(m, 0, f, ...)` into `open_memstream`,
  `rl_qwen4_metal_close`, `rl_qwen4_close`, `rl_qwen4_open`, `rl_qwen4_metal_open`, `rl_qwen4_metal_state_load` from
  `fmemopen`, position equal to `13 + 5 * k`, prefill the next 5 and `memcmp` with `ref[k]`. Success line:
  `redlite-qwen4 Metal reopen test: OK (3 cycles of save, close, open and load, logits bit-identical)`. Call it with
  `&fixture` after `idx_check(path, &head256)`.
- [ ] 9. `$GPU bash scripts/build_qwen4_metal.sh`. Expected: the new line four times (two runs, K/V in float32 and in
  half) and `Built ...`. This test is not expected to fail first: it checks the assumption B1 stands on. If it fails, stop
  and report. Commit: `dev88: model-free test of closing and reopening the Qwen4 Metal model`.
- [ ] 10. Q4. `q4srv` gains `const char *model, *ple; uint32_t context, threads, cache_mib; struct stat files[2];`, filled
  in `main` before the first open (`stat` of MODEL and, when given, of `--ple`). Two functions after `prefill_stored`:
  - `static int q4_load(void *user, char *error, size_t cap)`: the file check (`st_size`, `st_mtime`), then what `main`
    does today at 528 to 532, in that order, with the same messages in `error` (`Qwen4 open failed: %s`, `--batch %u: at
    most %u (32768 / top-k)`, `Metal backend open failed: %s`); then, with `c->mtp` set, `st.mtp && st.verify`, and
    `st.verify3` when `c->depth` is 2, else `the MTP block did not fit this time`. Success sets `history_len` and
    `mark_len` to 0. Every failure closes what it opened, in the order Metal then model, and leaves `c->m` and `c->info`
    NULL. `main` sets `c.batch`, calls it once with `c.mtp` 0, prints `error` when it fails, and keeps its MTP
    downgrade (533 to 543) as it is.
  - and:

```c
/* rl_server_backend.unload: the session goes to --state-dir (its whole history, then the last prompt's end, the prefix an
 * agent's next request extends: written last, so the trim keeps it longest), then the Metal state and the model close */
static void q4_unload(void *user) {
    q4srv *c = (q4srv *)user;
    char err[256] = "";
    if (c->states.dir && c->history_len && rl_qwen4_metal_position(c->m) == c->history_len) {
        const uint32_t mark = c->mark_len < c->history_len ? c->mark_len : 0u;
        /* two files over the limit: the trim after the mark's commit would delete the history just written */
        if (!mark || !c->states.max_bytes || q4_state_bytes(c, c->history_len) + q4_state_bytes(c, mark) <= c->states.max_bytes)
            q4_state_store(c, c->history, c->history_len);
        if (mark && rl_qwen4_metal_rewind(c->m, err, sizeof(err))) {
            if (c->mtp) memcpy(c->h_prev, c->mark_h, c->W * sizeof(float));
            q4_state_store(c, c->history, mark);
        }
    }
    rl_qwen4_metal_close(c->m);
    rl_qwen4_close(c->m);
    c->m = NULL;
    c->info = NULL;
    c->history_len = c->mark_len = 0;
}
```

  Option `--idle-unload` in the chain: `good = parse_u32(v, &scfg.idle_unload_s);`. Initialiser:
  `.load = q4_load, .unload = q4_unload`. `usage()`, after `--state-max-mib`:

```
  --idle-unload S     give the model's memory back after S seconds without a request (default 0 = never); the next request
                      loads it again first. With --state-dir the conversation is saved and restored, without it the next
                      turn reads its whole prompt again
```

  `native/redmetal_qwen4.m`, between `[warm waitUntilCompleted];` and `q4m_table_warm(m);`: when `warm.status` is not
  `MTLCommandBufferStatusCompleted`, write `the GPU could not hold the model: %s` (`warm.error.localizedDescription`, or
  `unknown`, as `q4m_wait` does) to `error` and `goto fail`; `fail:` closes the backend.
- [ ] 11. Both build scripts without a `warning:`, all server tests, step 9's command once more (its lines as before),
  commit: `dev88: redlite-qwen4-server --idle-unload`.
- [ ] 12. `scripts/dev/qwen4_server_check.py --unload` (needs `--ple`; `ap.error` without it; the same `--state-dir`
  option, default `.deps/q4unload-check`, emptied first, removed at the end). It says in the module doc what it does:
  `def unload_check(args) -> bool` and

```python
def footprint_gib(pid: int) -> float:
    """phys_footprint of a process, Activity Monitor's Memory column (proc_pid_rusage, RUSAGE_INFO_V4)."""
    buf = (ctypes.c_uint64 * 64)()   # 16 bytes of uuid, then 8-byte counters: phys_footprint is the eighth
    if ctypes.CDLL("/usr/lib/libSystem.dylib").proc_pid_rusage(pid, 4, ctypes.byref(buf)):
        raise OSError(f"proc_pid_rusage({pid}) failed")
    return buf[9] / 2**30
```

  (track C's `qwen4_ctx_mem.py` has a reader of its own; do not import it, a check script stays in one file). The run,
  every server through `start(...)` with `--context 131072`, requests greedy with `reasoning_effort` `off`, through
  `stream_chat` except where it says `post`:
  1. a server without `--idle-unload`: turn 1 (`PROMPT`) gives A1; turn 2 (`PROMPT`, A1, `FOLLOW_UP`) gives A2; stop;
  2. a server with `--idle-unload 5 --state-dir DIR`, started on a symbolic link to MODEL (same file name, in a
     temporary directory): turn 1 must equal A1; footprint loaded;
  3. three cycles: poll `/health` every 0.5 s (60 s at most) until `"loaded"` is false; read the footprint once a second
     until two readings differ by less than 0.05 GiB (30 s at most: `loaded` turns false before the memory is free);
     send **turn 2**, print its time to first token, cached tokens and the footprint; its text must equal A2;
  4. unloaded once more: point the link at the `--ple` file, send turn 2 with `post` (`stream_chat` does not return the
     status): 500, `changed on disk` in the body; point it back: turn 2 answers A2;
  5. unloaded once more: SIGINT, exit code 0.
  It passes when all texts match, every cached count is above 0, the log holds `restored from disk` and
  `model loaded again in` four times each and none of `not stored`, `create failed`, and the third unloaded footprint is
  less than 0.5 GiB above the first. Last line: `QWEN4 UNLOAD CHECK: YES` or `NO`, with `mtp_tag(args)`.
- [ ] 13. `$GPU` run of step 12, **once**, with nothing else on the GPU (command at the top of this page). Then
  `$GPU scripts/dev/local_ci.sh`. Commit: `dev88: the idle unload check on the real model`. Then, once each, the three
  real-model checks of track C's page, because the open path and `redmetal_qwen4.m` changed (the first takes more than an
  hour):

```bash
REDLITE_QWEN4_PLE="$PLE" REDLITE_QWEN4_CACHE_MIB=18432 $GPU scripts/dev/qwen4_metal_check.sh "$MODEL" --long > "$DEV88_OUT/B1/metal_check.log" 2>&1
$GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --mtp --mtp-depth 2 > "$DEV88_OUT/B1/server_check.log" 2>&1
$GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --state --mtp       > "$DEV88_OUT/B1/state_check.log" 2>&1
```

- [ ] 14. The result page, commit: `docs: dev88 idle unload`.

**Acceptance**
- All server tests: last line `OK` (or `OK (skipped=N)`); `scripts/dev/local_ci.sh`: `LOCAL CI: PASS`.
- `unload.log` ends with `QWEN4 UNLOAD CHECK: YES (--mtp --mtp-depth 2 --mtp-pmin1 0.7)`.
- `metal_check.log`: exit 0, every `qwen4.` line says `OK`. `server_check.log` ends with `QWEN4 SERVER CHECK: YES (--mtp
  --mtp-depth 2)`, `state_check.log` with `QWEN4 STATE CHECK: YES (--mtp --mtp-depth 1)`.

**Measurement.** One run of step 12 gives four numbers, a field observation and not a benchmark: footprint loaded,
footprint unloaded (first and third), time to first token after a reload (three values), milliseconds of the reloads
from the log. Name the file cache as warm. Keep rule: the check says YES. If the third unloaded footprint is 0.5 GiB or
more above the first, the feature is not merged: report the three values and `footprint -p PID` of the last state.

**Traps**
- The first GPU panic on this Mac came after "dozens" of 17 to 29 GiB GPU load and unload cycles, a state recorded as
  "not proven to matter" (`docs/WHAT_DID_NOT_WORK.md`, "Kernel panics in the GPU driver"). Step 12 loads the model six
  times. Never put it in a loop or in a regression suite. A server with `--idle-unload 900` makes such cycles in normal
  use, several a day: the result page says that this is not measured.
- **`c->info` points into the model** and dangles after `rl_qwen4_close`. `grep -n 'c->info\|c\.info'` in Q4: every use
  must be in `main` before `rl_server_run`, in `q4_load`, in `q4_generate`, or in a function only `q4_generate` or
  `q4_unload` (before its close) reaches: `draft_rows` and `q4_key` today, both right as they are.
- The order is Metal, then model (`native/redlite_native_qwen4.h`, "Close the backend before rl_qwen4_close").
- The in-memory mark dies with the Metal state: `mark_len` must be 0 after a load, or the next request rewinds to
  nothing. `q4_load` sets it.
- An exact repeat of the last prompt cannot restore the checkpoint at its end: a restored prefix is strictly shorter
  than the prompt (Q4 269). That is why the check sends a follow-up turn first; the second and third cycle restore the
  end of turn 1 again.
- `q4_state_store` skips a file that exists and one above `--state-max-mib` (default 8192). A full 131072 context is
  about 6.3 GiB per file (50.7 KiB per token, `docs/REDLITE_DEV87_STATE.md`): from about 82,000 tokens on, two files do
  not fit the default, hence the test in `q4_unload`.
- `rl_qwen4_metal_open` and `_close` have their own autorelease pools (`redmetal_qwen4.m` 1147, 1424); the worker thread
  has none. A new Objective-C call outside them leaks until the thread ends.
- A new pipeline or buffer field of `rl_metal_engine` must be set to nil in `q4m_free_engine` (1105), or each cycle
  leaks it: the struct is `calloc`'d, ARC does not release it. Instance variables of `Q4Metal` are released by ARC. At
  `ee851cb` the list is complete; C1 and C2 may have added fields.
- The n-gram table is read in the background after each load (`q4m_table_warm`, 1395); its block owns what it uses, so
  an unload during the read is safe.

**Result page.** Section "B1. Idle unload" in `docs/REDLITE_DEV88_SERVICE.md`: what is written to disk and when, what
answers while unloaded, the four numbers with date, file and command, and the sentence that a reload from an evicted
file cache is not measured (unless it is); how many cycles were run (the six loads of step 12, date, macOS version),
that weeks of cycles are not measured, with a link to the panic entry of `docs/WHAT_DID_NOT_WORK.md` and its "not proven
to matter", and that the log counts the unloads; that the port is taken before the model is loaded. B3 has created the
page; if it is not on your branch, stop: the first wave is not merged yet. Entries for shared files: CHANGELOG
"`redlite-qwen4-server --idle-unload S`: the model leaves memory after S seconds without a request and comes back for the
next one; with `--state-dir` the conversation is kept" and "`redlite-qwen4-server` takes its port before it loads the model: a busy port fails at once";
CLAUDE.md, two lines: the option, and
`python3 scripts/dev/qwen4_server_check.py MODEL --ple TABLE --unload [--mtp ...]   # dev88: three idle unload cycles, footprint, same answers`.

---

## B2. Launcher: idle unload for `--native`, port check, native default build, process handling

**Outcome.** `redlite serve` and `redlite delegate` pass `--idle-unload` to the native server, fail at once on a busy
port, run the documented native download without naming it, and leave no process behind.

**Files**
- Modify `redlite/runner.py`: `call_native_foreground` (92), `run_server` (260, the last `subprocess.call(cmd)` of that
  function), `qwen4_native_server_cmd` (284).
- Modify `redlite/cli.py`: `_qwen4_cmd` and `_serve_qwen4` (made by B3 from 658), `cmd_delegate` (772), `cmd_serve` (804),
  the `serve --idle-unload` help (1041), `DELEGATE_EPILOG` (753).
- Modify `redlite/planner.py`: after `select_qwen4_model` (366).
- Modify `redlite/worker.py`: after `server_ok` (119), `ensure_server` (149), `run_pi`'s `finally` (337), `delegate` (386).
- Modify `docs/REDLITE_DEV86_SUBAGENT.md` 35, 41 to 45, 82, 154, 610 to 622, 727, 815; `SKILL.md` 47 to 48.
- Tests: `tests/test_runner.py`, `tests/test_qwen4.py` (255), `tests/test_worker.py` (412, 419).

**Interfaces**
- Consumes from B1: `redlite-qwen4-server --idle-unload N`, and that this server holds its port while it loads. From A5:
  `"model"` in `/health`. From B3: `service.port_busy(host, port) -> str | None`, `service.address(cmd) -> tuple[str, int]`,
  `cli._qwen4_cmd(args) -> list[str]`, `worker.server_log(port) -> Path`, the service branch of
  `ensure_server`. From E1: nothing but its edits in the same files; keep them.
- Produces: `qwen4_native_server_cmd(..., kv: str | None = None, idle_unload: int | None = None)`;
  `planner.select_qwen4_native_model(models_dir: str | Path, ram_bytes: int) -> Path | None`;
  `worker.foreign_server(port: int, model_id: str, host: str = "127.0.0.1") -> str | None`;
  `worker.stop_process(proc: subprocess.Popen, wait: float) -> None`.

**Decisions**
- (a) `--idle-unload N` goes in front of `extra`. `redlite serve --idle-unload` without `--qwen4` exits 2:
  `--idle-unload needs --qwen4: the Qwen3 servers keep their model loaded` (today it is ignored without a word). With
  `--native`, `--idle-unload` and no `--state-dir`, `serve` prints `[redlite] note: without --state-dir the conversation is
  lost at each unload and the next turn reads its whole prompt`.
- (b) `_serve_qwen4`, without `--dry-run`: `service.port_busy(*service.address(cmd))` not None ends with `_die(message)`,
  exit 2, after the command is built and before it runs. Both engines. The address is the command's, not `args.host` and
  `args.port`: `--engine-args --port N` wins in the engine. Both engines hold their port while they load (B1 for the
  native one, llama-server always did), so this also refuses a second `serve` during the first one's load, and one next to
  a loading login service.
- (c) With `--native` and no name, the first of these on disk, whatever the RAM: `qwen4_ista_iq3s`, `qwen4_ista_iq3xxs`,
  `qwen4_swift_ista_iq3s` (each `VARIANTS[k].subdir / VARIANTS[k].filename`); what `select_qwen4_model` returns (the
  Unsloth builds); `qwen4_swift_q4`; the first of `qwen4_models()`. The ISTA files come first because the native
  defaults were measured on ISTA IQ3_S and hold all of its experts in 18432 MiB; UD-Q4_K_XL needs about 22 GiB for that
  (`docs/REDLITE_DEV86_QWEN4_PLAN.md`), and at 18432 the server would drop MTP. So a Mac with both files changes build
  with `--native` and no name: the CHANGELOG says so. llama.cpp's default and its message do not change. With `--native`
  and nothing on disk, exit 2: `No Qwen4 model found in DIR. Download one: redlite download qwen4-ista-iq3s, and redlite
  download qwen4-table`.
- (d) SIGTERM to the launcher goes on to the engine, and the launcher returns the engine's exit code. The handler is
  installed before the engine starts and the old one put back after. `run_server` uses `call_native_foreground` too.
- (d) A delegate that ends early (Ctrl-C, SIGTERM, an exception) stops pi: `kill_descendants(proc.pid)`, SIGTERM to pi's
  group, 5 s, SIGKILL. `cmd_delegate` turns SIGTERM into `sys.exit(143)`, so the same `finally` runs. Exit codes: 130
  after Ctrl-C (as `main` does today), 143 after SIGTERM.
- (d) A server that `ensure_server` started and that did not answer in time is stopped: SIGTERM to its group, 30 s,
  SIGKILL. The same when the wait is interrupted. One that did answer is left running, as today.
- (d) One lock file per port, `STATE_DIR/qwen4-server-PORT.lock`, `fcntl.flock(LOCK_EX | LOCK_NB)`, held while the server
  is being started. The kernel frees it when its owner dies, so a stale file means nothing; it is never deleted.
  `ensure_server` starts a server only when it has the lock **and** nobody holds the port; until then it waits for
  `/health`. The second condition is the server somebody started by hand that is still loading.
- (d) `delegate` asks who answers on the port before it calls `ensure_server` (so a stranger is refused at once) and again
  before it uses the server (somebody else may have started it meanwhile). A stranger is refused with
  `port P is taken by another server (WHY): stop it or pass another --port`:

| `GET /health` | `GET /v1/models` | `foreign_server` returns |
| --- | --- | --- |
| no connection, or no answer within 3 s | not asked | None: nobody there, or a server still loading |
| `"model"` equals `model_id` | not asked | None |
| `"model"` is another string | not asked | `it serves MODEL` |
| no `"model"` (llama-server, an older Red Lite), or any status but 200 | 200, `data[0].id` equals `model_id` | None |
| the same | 200 with another id | `it serves ID` |
| the same | 200 without an id, or 404 | `it is not a Red Lite server` |
| the same | 401, any other status (llama-server answers 503 while it loads), no connection | None: it cannot be told, pi's request will say |

  No request carries the key. The pinned llama-server does not wake for `GET /models` (its README, "Sleeping on Idle").

**Steps**

- [ ] 1. `tests/test_runner.py`, in `ForegroundCallTests`:

```python
    def test_sigterm_reaches_the_native_child(self):
        import signal
        import sys
        from redlite.runner import call_native_foreground
        child = ("import os, signal, sys, time\n"
                 "signal.signal(signal.SIGTERM, lambda *a: sys.exit(7))\n"
                 "os.kill(os.getppid(), signal.SIGTERM)\n"
                 "time.sleep(10)\n"
                 "sys.exit(1)\n")
        before = signal.getsignal(signal.SIGTERM)
        self.assertEqual(call_native_foreground([sys.executable, "-c", child]), 7)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)
```

  Run only this test: before the change the signal kills the test process itself (exit code 143). Then implement in
  `call_native_foreground`: a handler that calls `proc.send_signal(signal.SIGTERM)`, or raises `SystemExit(143)` while
  `proc` is still None. `run_server` line 260 becomes `return call_native_foreground(cmd)`. Commit:
  `dev88: SIGTERM to the launcher stops the engine`.
- [ ] 2. `tests/test_qwen4.py` (add `import socket`, and `select_qwen4_native_model` to the import from
  `redlite.planner`). In `test_native_flag_reaches_the_dry_run_command_line` replace the two lines that expect
  a refusal (255, 256) with `self.assertIn("--mtp-pmin1 0.7 --idle-unload 30", dry_run(48, "--idle-unload", "30"))` and
  `self.assertIn("without --state-dir", dry_run(48, "--idle-unload", "30"))`. Add:

```python
    def test_idle_unload_needs_qwen4(self):
        for argv in (["serve", "--native", "--idle-unload", "30"], ["serve", "m.gguf", "--idle-unload", "30"]):
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit) as stop:
                cli.main(argv)
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("--idle-unload needs --qwen4", err.getvalue())

    def test_a_busy_port_stops_serve_before_the_engine(self):
        with tempfile.TemporaryDirectory() as d, socket.socket() as other, \
                mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=48 * GIB)), \
                mock.patch.object(runner, "_first_existing", side_effect=lambda paths: paths[0]), \
                mock.patch.object(cli, "run_qwen4_server", return_value=0) as run, \
                mock.patch("sys.stdout", new_callable=io.StringIO), mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            model = Path(d) / "m.gguf"
            model.write_bytes(b"x")
            other.bind(("127.0.0.1", 0))
            other.listen()
            argv, port = ["serve", "--qwen4", str(model)], ["--port", str(other.getsockname()[1])]
            for rest in (port, ["--native", *port], ["--native", "--engine-args", *port]):   # the engine takes the last --port
                err.seek(0), err.truncate()
                with self.assertRaises(SystemExit) as stop:
                    cli.main(argv + rest)
                self.assertEqual(stop.exception.code, 2)
                self.assertIn("in use", err.getvalue())
                run.assert_not_called()
            self.assertEqual(cli.main(argv + port + ["--dry-run"]), 0)   # a dry run does not look at the port
            run.assert_called_once()

    def test_native_takes_the_first_build_on_disk(self):
        ista = "ISTA-IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
        swift = "SWIFT-Q4_K_XL/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf"
        ud = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        other = "MINE/x-00001-of-00002.gguf"
        for present, want in (([swift, ista], ista), ([swift, other], swift), ([other], other), ([ista, ud], ista),
                              ([ud, swift], ud), ([], None)):
            with tempfile.TemporaryDirectory() as d:
                for rel in present:
                    (Path(d) / "qwen4" / rel).parent.mkdir(parents=True)
                    (Path(d) / "qwen4" / rel).write_bytes(b"x")
                self.assertEqual(select_qwen4_native_model(d, 48 * GIB), Path(d) / "qwen4" / want if want else None, present)
```

  Check the four file names against `redlite/model_catalog.py` 157 to 173 before you rely on them. Run: these fail.
  Implement (a), (b), (c); `test_without_a_default_build_the_builds_present_are_named` (103) must stay green as it is.
  Commit: `dev88: serve --qwen4 --native takes --idle-unload and picks a build on disk; a busy port fails at once`.
- [ ] 3. `tests/test_worker.py`. In `test_context_native_state_dir_and_errors` drop the `(["--native", "--idle-unload",
  "60"], ...)` case and assert `self.run_cli(["--native", "--idle-unload", "60"])[0]["idle_unload"] == 60`. In
  `test_the_probe_sends_no_key_and_delegate_writes_only_the_command` the fake answers
  `{"status":"ok","model":"qwen4-35b-a3b"}` and the assertion on `got` becomes `self.assertEqual(set(got), {None})`
  (a call now probes more than once). Add, in `StartedServerTests` (`import fcntl, signal` at the top):

```python
    def test_a_second_delegate_waits_for_the_first_ones_server(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(worker, "STATE_DIR", Path(d)), \
                mock.patch.object(worker, "server_ok", side_effect=[False, False, True]), \
                mock.patch.object(worker.subprocess, "Popen", side_effect=AssertionError("a second server")), \
                mock.patch.object(worker.time, "sleep"), mock.patch("sys.stderr", new_callable=io.StringIO), \
                open(Path(d) / "qwen4-server-8099.lock", "w") as first:
            fcntl.flock(first, fcntl.LOCK_EX)
            self.assertTrue(worker.ensure_server(8099, 1024))

    def test_a_server_somebody_else_loads_is_waited_for(self):
        from redlite import service
        with tempfile.TemporaryDirectory() as d, mock.patch.object(worker, "STATE_DIR", Path(d)), \
                mock.patch.object(worker, "server_ok", side_effect=[False, False, True]), \
                mock.patch.object(service, "port_busy", return_value="in use"), \
                mock.patch.object(worker.subprocess, "Popen", side_effect=AssertionError("a second server")), \
                mock.patch.object(worker.time, "sleep"), mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertTrue(worker.ensure_server(8099, 1024))
        self.assertIn("port 8099", err.getvalue())

    def test_a_server_that_never_answers_is_stopped(self):
        for waits, signals in (([0], [signal.SIGTERM]), ([subprocess.TimeoutExpired("x", 30), 0], [signal.SIGTERM, signal.SIGKILL])):
            proc = mock.Mock(pid=4242, returncode=None, poll=lambda: None, wait=mock.Mock(side_effect=waits))
            with tempfile.TemporaryDirectory() as d, mock.patch.object(worker, "STATE_DIR", Path(d)), \
                    mock.patch.object(worker, "server_ok", return_value=False), \
                    mock.patch.object(worker.subprocess, "Popen", return_value=proc), \
                    mock.patch.object(worker.os, "killpg") as kill, mock.patch("sys.stderr", new_callable=io.StringIO):
                self.assertFalse(worker.ensure_server(8099, 1024, wait=0))
            self.assertEqual(kill.mock_calls, [mock.call(4242, s) for s in signals])
```

  Add a class `ForeignServerTests`: an `http.server` on an ephemeral port that answers `/health` and `/v1/models` from two
  class attributes `(status, body)`, one `subTest` per row of the table above, plus one `worker.delegate` call (fake pi
  on PATH, as in `RefusedRequestTests`) whose report is `ok` false with `is taken by another server (it serves other)`.
  Add a class `StoppedDelegateTests` with `test_ctrl_c_and_sigterm_stop_pi`: a fake `pi` that starts
  `subprocess.Popen(["sleep", "1000"], start_new_session=True)`, writes both process ids to a file named `pids` in its
  directory and sleeps; the same HTTP fake answering as Qwen4;
  `subprocess.Popen([sys.executable, "-m", "redlite.cli", "delegate", "--no-start", "--context", "4096", "--port", PORT,
  "--cwd", WORK, "x"], preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))` with the fake on PATH,
  `PYTHONPATH` = the repository root and `REDLITE_STATE_DIR` in the temporary directory. The `preexec_fn` is needed: a
  test run started with `&` from a script passes an ignored SIGINT on, and Python then never raises KeyboardInterrupt.
  Cleanups, registered before the first signal, SIGKILL the delegate and both ids of `pids` (ignore
  `ProcessLookupError`), or the run that is meant to fail leaves them behind. For `(signal.SIGINT, 130)` and
  `(signal.SIGTERM, 143)`: wait for `pids`, send the signal to the delegate process, assert its exit code within 15 s, and
  that `os.kill(pid, 0)` raises `ProcessLookupError` for both ids within 5 s.
- [ ] 4. Run them to see them fail, then implement (d) in `worker.py`. `ensure_server` after its first `server_ok` check
  and B3's service branch; `t0` is taken at the top of the function, so `wait` limits the whole call:

```python
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_DIR / f"qwen4-server-{port}.lock", "a") as lock:   # closed, so freed, on every way out
        held = told = False
        while True:
            held = held or _try_lock(lock)          # flock LOCK_EX | LOCK_NB; False on BlockingIOError
            if server_ok(port):
                return True
            if held and not service.port_busy("127.0.0.1", port):
                break                               # ours to start
            if time.monotonic() - t0 >= wait:
                return False
            if not told:
                print(f"[redlite] port {port}: another server is starting there, waiting up to {wait} s for it", file=sys.stderr)
                told = True
            time.sleep(2)
        # ... start the server and wait for it, as today, inside this `with`
```

  Around today's wait: `stop_process(proc, 30)` on the time limit, and in an `except BaseException:` that raises again.
  `run_pi`: in the `finally`, `if proc.poll() is None: kill_descendants(proc.pid); stop_process(proc, 5)`. `delegate`:
  `foreign_server(port, model_id)` right before the server check and right after it, both before `git_changes`.
  `cmd_delegate`: remove the refusal (787 to 789), install and restore the SIGTERM handler. Run the three test modules:
  `OK`. Commit: `dev88: delegate starts one server per port, knows whose it is, and stops what it started`.
- [ ] 5. Text. `serve --idle-unload` help: `--qwen4: unload the model after SECONDS without a request; the next request
  loads it again (llama-server --sleep-idle-seconds, or the native server's --idle-unload)`. SUBAGENT.md: at 35, 82, 154
  and 727 the statements that it is llama.cpp only or refused with `--native` go; section 9 gains three sentences: the
  native server has the option too, with `--state-dir` it saves the conversation and restores it, without it the next turn
  reads everything again (numbers, and what is not measured about repeated load cycles: link to
  `REDLITE_DEV88_SERVICE.md`, B1). The two bullets at 41 to 45 become: without a name `serve --qwen4` uses UD-Q4_K_XL, and
  with `--native` the first build on disk, ISTA IQ3_S before the others; `delegate` uses a server on its port only when
  it serves `qwen4-35b-a3b`, and refuses any other by name. `DELEGATE_EPILOG` gains, after the line of code 1,
  `  130, 143  interrupted (Ctrl-C, SIGTERM): pi and the commands it runs were stopped`, and
  `test_delegate_help_lists_the_exit_codes` checks for `130, 143  interrupted`. At 815 "tested by its command line only" is
  said of llama-server. `SKILL.md` 48: `no --idle-unload` becomes `--idle-unload works there too`. Commit:
  `docs: --idle-unload on both Qwen4 servers`.
- [ ] 6. `ruff`, `make test`, result page, commit.

**Acceptance.** `make test`: last line `OK` or `OK (skipped=N)`.
`grep -rn 'keeps the model loaded\|llama-server option' redlite/` prints nothing. On the development Mac, CPU only:

```bash
REDLITE_MODELS="$REDLITE_MAIN/models" PATH="$REDLITE_MAIN/.deps/redmetal:$PATH" ./bin/redlite serve --qwen4 --native --idle-unload 900 --dry-run
```

says `model Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` and its last line ends in `--idle-unload 900`.

**Traps**
- The handler of step 1 runs in the main thread while `proc.wait()` holds its lock: `send_signal` copes with that,
  `proc.poll()` and `proc.wait()` in the handler do not. Only send.
- pi has a session of its own (`start_new_session=True`) and starts each command in another: Ctrl-C in the terminal
  reaches neither. Killing pi's group alone leaves its commands running; `kill_descendants` must come first, while pi is
  still their parent.
- On macOS a server that holds its port while it loads does not refuse connections, it lets them wait: every probe here
  needs its timeout (`server_ok` 3 s, `port_busy` 1 s), and one turn of a wait loop can take 6 s.
- `StartedServerTests` replaces `time.sleep` with a mock: a wait loop with no other exit would spin for 600 s.
- `foreign_server` must not raise: a connection error returns None (many tests patch `server_ok` and have no server).
- E1 changed `delegate` and `format_report` just before: merge `main` first and keep `file_state` and `capped`.

**Result page.** Section "B2. Launcher and delegate": the rules above in user words, the exit codes, the identity
table, the order of builds with `--native`. Entries for shared files: CHANGELOG, one line per letter (a) to (d), the one
for (c) saying that a Mac with both files now runs ISTA IQ3_S; README, lines 226 and 450, and `site/index.html` 599:
the native server can unload too; CLAUDE.md: `redlite serve --qwen4 NAME --native --idle-unload S`,
`redlite serve --qwen4 --native   # dev88: without a name, the first build on disk`.

---

## B3. `redlite service` (a login service)

**Outcome.** `redlite service install -- --qwen4 ista-iq3s --native --api-key-file FILE` makes the server start at login
and come back after a crash; one command removes it.

**Files**
- Create `redlite/service.py`, `tests/test_service.py`, `docs/REDLITE_DEV88_SERVICE.md`.
- Modify `redlite/cli.py`: `NATIVE_MODELS_DIR` (28), `qwen4_model_arg` (646), `_serve_qwen4` (658, split), `build_parser`
  (before `sub.add_parser("setup-claude-code"`), a new `cmd_service`.
- Modify `redlite/worker.py`: `ensure_server` (154, `if server_ok(port):`), `delegate` (389, the log path in `started`).
- Modify `tests/test_worker.py`: one test in `StartedServerTests`.
- Modify `docs/REDLITE_DEV86_SUBAGENT.md`: after line 37 (`Stop it with`).
- `pyproject.toml` and `scripts/package_release.sh` need no change: both take the whole `redlite` folder.

**Interfaces**
- Consumes: nothing from other tracks.
- Produces in `redlite/cli.py`: `_qwen4_cmd(args: argparse.Namespace) -> list[str]`; `_serve_qwen4(args) -> int`, now
  `return run_qwen4_server(_qwen4_cmd(args), args.dry_run)`; `cmd_service(args) -> int`.
- Produces in `redlite/worker.py`: `server_log(port: int) -> Path`: `service.log_path()` when `service.serves(port)`,
  else `STATE_DIR / f"qwen4-server-{port}.log"`.
- Produces in `redlite/service.py`:

```python
LABEL = "com.redlite.server"
LOG_LIMIT = 10 * 1024 * 1024
HEALTH_WAIT = 600
AGENT_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

def plist_path() -> Path                                    # Path.home() / "Library/LaunchAgents/com.redlite.server.plist"
def log_path() -> Path                                      # Path.home() / "Library/Logs/redlite/server.log"
def target() -> str                                         # f"gui/{os.getuid()}/{LABEL}"
def launchctl(*args: str) -> int                            # subprocess.run(["launchctl", *args]): exit code only, output discarded; 127 when there is none
def loaded() -> bool                                        # launchctl("print", target()) == 0
def address(cmd: list[str]) -> tuple[str, int]              # last --host and --port of a command; 127.0.0.1, 8080
def installed_address() -> tuple[str, int] | None           # address() of the plist's ProgramArguments; None without a readable plist
def serves(port: int) -> bool                               # installed for this port on 127.0.0.1, 0.0.0.0 or ::, and loaded() (asked last)
def start() -> int                                          # launchctl("kickstart", target()): starts a stopped job, leaves a running one alone
def health(host: str, port: int) -> str | None              # the /health body when it holds "ok", 3 s timeout
def port_busy(host: str, port: int) -> str | None           # a message when the port cannot be used
def plist_dict(cmd: list[str], keep_awake: bool) -> dict
def install(cmd: list[str], keep_awake: bool = False, dry_run: bool = False) -> int
def uninstall(dry_run: bool = False) -> int
def restart(dry_run: bool = False) -> int
def status() -> int
def logs(lines: int = 50, follow: bool = False) -> int
```

**Decisions**
- Command line. `redlite service install [--keep-awake] [--no-api-key] [--dry-run] -- SERVE ARGS`, `uninstall
  [--dry-run]`, `restart [--dry-run]`, `status`, `logs [-n N] [-f]`. The part after `--` is what one would type after
  `redlite serve`: an `argparse.REMAINDER` positional `serve_args`, a leading `--` dropped by hand (whether argparse
  keeps it depends on the Python version), then `build_parser().parse_args(["serve", *rest])`. Exit 2 when it has no
  `--qwen4` (`redlite service runs redlite serve --qwen4: put its options after --, for example redlite service install
  -- --qwen4 ista-iq3s --native --api-key-file FILE`) or has a `--dry-run` of its own.
- **`launchctl` is always run by its bare name.** The tests put a fake first on PATH, and that is all that keeps them away
  from the real launchd of the Mac they run on: `/bin/launchctl` in the code would load and unload real jobs.
- The split. `_qwen4_cmd` is today's `_serve_qwen4` unchanged, checks, notes and both `except FileNotFoundError`
  included, with `return run_qwen4_server(X, args.dry_run)` replaced by `return X` in both branches. One line is new at
  its top: the `--state-dir` check of `cmd_serve` (`args.state_dir` without `args.native`, same message), because
  `cmd_service` does not pass through `cmd_serve`, and without it the directory would be dropped without a word.
- **ProgramArguments is the engine itself**, not `python -m redlite.cli serve`: a Python parent in between does not
  forward SIGTERM (`call_native_foreground`), so launchd would stop the parent and kill the server.
- **Every path absolute.** `NATIVE_MODELS_DIR` ends in `.expanduser().absolute()`, `qwen4_model_arg` returns
  `model.absolute()`, `install` uses `os.path.abspath(cmd[0])`. Never `resolve()` on the engine: `/opt/homebrew/bin/...`
  is a link that survives an upgrade, its target does not. The key file and the state directory are absolute already.
  An `--engine-args` value that does not start with `-` or `/` and names an existing path is refused, exit 2:
  `--engine-args X: launchd starts in /, give the full path`.
- The key. Both questions are put to the built command, never to the parsed arguments, because the engine takes the last
  `--host`, also one inside `--engine-args`: the key is there when `"--api-key-file" in cmd`; the host is
  `address(cmd)[0]`. Without a key: exit 2 unless `--no-api-key` was given and `_loopback(host)` holds. Messages: `redlite
  service install needs --api-key-file FILE after -- (or --no-api-key for a server only this Mac reaches)`,
  `--no-api-key is accepted only with a loopback --host`.
- `delegate` asks 127.0.0.1. A service on any other host than 127.0.0.1, 0.0.0.0 or `::` (also `localhost`, which macOS
  resolves to `::1` first) gets a note on stderr: `[redlite] note: redlite delegate on this Mac asks 127.0.0.1 and will
  not find a server on HOST: it would start its own`.
- The plist, written with `plistlib.dumps`, mode 0644, exactly these keys:

| Key | Value | Why |
| --- | --- | --- |
| `Label` | `com.redlite.server` | |
| `ProgramArguments` | the command; with `--keep-awake`, `/usr/bin/caffeinate`, `-s` in front | |
| `RunAtLoad` | true | starts at login |
| `KeepAlive` | `{"SuccessfulExit": False}` | restart after a crash; `true` would also restart a clean stop |
| `ThrottleInterval` | 60 | a server that cannot start tries once a minute |
| `ExitTimeOut` | 30 | a generation gets time to end |
| `ProcessType` | `Interactive` | unset, launchd limits CPU and disk (man launchd.plist) |
| `Umask` | 63 | decimal for 077 (a plist integer is decimal): the log may quote requests |
| `StandardOutPath`, `StandardErrorPath` | `log_path()` | one file |
| `EnvironmentVariables` | `PATH` = `AGENT_PATH`, and every variable of the installing shell whose name starts with `RL_` | launchd's PATH has no Homebrew; `_qwen4_cmd` counts on inheriting `RL_QWEN4_KV_F16` (cli.py:693). Nothing else is copied |

- `port_busy`. A bind alone misses a real case: on macOS, binding 127.0.0.1:P succeeds while another program has
  0.0.0.0:P, and the other way round, when both set `SO_REUSEADDR`, as our server does (S.c 2546). A connect alone misses
  a server that holds its port while it loads (B1). So connect, then try both addresses:

```python
def port_busy(host: str, port: int) -> str | None:
    try:
        socket.create_connection((_reach(host), port), timeout=1).close()
        return f"{host}:{port} is in use: another server answers there (lsof -nP -iTCP:{port} -sTCP:LISTEN names it); stop it or pass another --port"
    except OSError:
        pass
    for h in (host, {"127.0.0.1": "0.0.0.0", "0.0.0.0": "127.0.0.1"}.get(host, host)):
        try:
            family, kind, _, _, where = socket.getaddrinfo(h, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0]
            with socket.socket(family, kind) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # a port in TIME_WAIT is free
                s.bind(where)
        except OSError as e:
            return f"cannot listen on {host}:{port}: {e.strerror or e} (a server there may still be loading its model)"
    return None
```

  `_reach(host)`, the address to connect to: `{"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)`.
  `health` uses it too, with `[...]` around an address that contains `:`.
- `install`, in this order. Refusals and failures go to stderr, what succeeded to stdout. Port 0 is refused, exit 2:
  `--port 0 takes another port at every start: name one`. A warning, not a refusal, on stderr for each path under `~/Desktop`,
  `~/Documents`, `~/Downloads`, `~/Library/Mobile Documents` or `/Volumes`: `[redlite] note: PATH is in a folder macOS
  protects: the service may wait for a permission prompt, or fail, when it starts`. With `--dry-run`: print the plist, then
  `$ launchctl enable TARGET` and `$ launchctl bootstrap gui/UID PLIST`, and return 0; no port check, no `launchctl`,
  nothing written.
  1. `was = loaded()`. When not loaded, or when the address differs from `installed_address()`: `port_busy` → print
     `redlite: MESSAGE`, return 2.
  2. When loaded: `bootout`, wait until `loaded()` is false (40 s at most), then `port_busy` again (return 2).
  3. Create both folders, rotate the log, write the plist.
  4. `launchctl enable TARGET`, exit code ignored: a job that was ever disabled cannot be bootstrapped, and that survives
     a reboot (man launchctl). Then `launchctl bootstrap gui/UID PLIST`, up to 5 times, 1 s apart (it can fail while the
     old job is still leaving). Still failing: `launchctl bootstrap failed (exit N); the plist is in place: redlite
     service restart tries again`, 1.
  5. `_wait` for `health`, `HEALTH_WAIT`. It answers: print the address, the log, `starts at login; remove
     it with: redlite service uninstall`, return 0. It does not: `the service is loaded but /health did not answer:
     redlite service logs`, return 1.
- `_wait` counts tries as well as time: the tests mock `sleep`, and a probe of a server that is loading takes its whole
  3 s timeout.

```python
def _wait(test, seconds: int) -> bool:
    end = time.monotonic() + seconds
    for _ in range(seconds):
        if test():
            return True
        if time.monotonic() >= end:
            break
        time.sleep(1)
    return False
```

- Rotation, in `install` and `restart` only: a log above `LOG_LIMIT` is renamed `server.log.1`, replacing the last one.
- `restart`: no plist → message, 3. Rotate; loaded → `kickstart -k TARGET`; not loaded → `enable`, then `bootstrap`, as in
  install's point 4. A failure → `launchctl kickstart failed (exit N)` (or `bootstrap`), 1. Otherwise 0 at once, without
  waiting: `restarting: redlite service status says when it answers`.
- `uninstall`: `bootout` when loaded, wait, delete the plist; logs and models stay; not installed is not an error (0).
- `status` prints four lines, `installed: yes (PLIST)` or `no`, `loaded: yes` or `no`, `health: BODY` as it came or
  `no answer`, `log: PATH`; without an answer from a loaded job a fifth, `start it with: redlite service restart`. Returns
  0 when `/health` answers, 1 when installed or loaded without an answer, 3 when neither (then `/health` is not asked).
- `logs`: `tail -n N [-F] FILE`, run by its bare name with `subprocess.run`; no file: message, 1.
- The text of `launchctl print` is never read (its manual says it is not an interface): only exit codes.
- `delegate`: when `service.serves(port)`, `ensure_server` prints `[redlite] the login service is loaded for port P:
  waiting up to N s for it (log: PATH)`, calls `service.start()` once, exit code ignored, and waits for `/health`. It
  starts no server of its own. The `start` is needed: `loaded()` says that launchd knows the job, not that it runs, and
  after a clean stop (`kill` of the server's PID, as our documents teach) launchd does not start it again by itself.

**Steps**

- [ ] 1. `tests/test_qwen4.py`: run the module, all green. Split `_serve_qwen4`, make the two paths absolute, run it again:
  still green with no edit to it. Add `test_models_folder_is_absolute`: a subprocess
  `python3 -c "from redlite import cli; print(cli.NATIVE_MODELS_DIR)"` with `REDLITE_MODELS=models` prints a path that
  starts with `/`. Commit: `dev88: the Qwen4 command line is built apart from running it`.
- [ ] 2. Create `tests/test_service.py`:

```python
"""dev88: redlite service with a fake launchctl and a temporary HOME: nothing here reaches the real launchd."""
import contextlib
import http.server
import io
import os
from pathlib import Path
import plistlib
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from redlite import cli, runner, service

GIB = 1024 ** 3
KEY = "fake-key-for-tests-0123456789"
REAL_HEALTH, REAL_RUN = service.health, subprocess.run
FAKE_LAUNCHCTL = """#!/bin/sh
echo "$@" >> "$FAKE_DIR/calls"
case "$1" in
  print) [ -f "$FAKE_DIR/loaded" ] || exit 113 ;;
  bootstrap) if [ -f "$FAKE_DIR/leaving" ]; then rm "$FAKE_DIR/leaving"; exit 5; fi; touch "$FAKE_DIR/loaded" ;;
  bootout) rm -f "$FAKE_DIR/loaded" ;;
esac
exit 0
"""


def run_by_name(cmd, *args, **kw):
    """In place of subprocess.run: a path instead of a name would reach the real launchd."""
    if cmd[0] not in ("launchctl", "tail"):
        raise AssertionError(f"not run by its bare name: {cmd}")
    return REAL_RUN(cmd, *args, **kw)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = d = Path(tmp.name).resolve()
        for name in ("bin", "home", "models", "state"):
            (d / name).mkdir()
        (d / "bin" / "launchctl").write_text(FAKE_LAUNCHCTL)
        (d / "bin" / "launchctl").chmod(0o755)
        (d / "models" / "m.gguf").write_bytes(b"x")
        (d / "key").write_text(KEY + "\n")
        env = {"PATH": f"{d / 'bin'}{os.pathsep}{os.environ['PATH']}", "HOME": str(d / "home"), "FAKE_DIR": str(d)}
        for p in (mock.patch.dict(os.environ, env), mock.patch.object(cli, "NATIVE_MODELS_DIR", d / "models"),
                  mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=48 * GIB)),
                  mock.patch.object(runner, "_first_existing", side_effect=lambda paths: paths[0]),
                  mock.patch.object(service, "health", return_value='{"status":"ok"}'), mock.patch.object(service.time, "sleep"),
                  mock.patch.object(service.subprocess, "run", side_effect=run_by_name)):
            p.start()
            self.addCleanup(p.stop)
        self.assertEqual(shutil.which("launchctl"), str(d / "bin" / "launchctl"))   # never the real one
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.plist = d / "home" / "Library" / "LaunchAgents" / "com.redlite.server.plist"
        self.logfile = d / "home" / "Library" / "Logs" / "redlite" / "server.log"
        self.serve = ["--qwen4", str(d / "models" / "m.gguf"), "--native", "--port", str(self.port), "--api-key-file", str(d / "key")]
        self.target = f"gui/{os.getuid()}/com.redlite.server"
        self.enable = f"enable {self.target}"
        self.bootstrap = f"bootstrap gui/{os.getuid()} {self.plist}"

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(["service", *argv])
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def calls(self):
        f = self.d / "calls"
        lines = f.read_text().splitlines() if f.exists() else []
        f.unlink(missing_ok=True)
        return lines

    def dry_plist(self, *argv):
        rc, out, err = self.run_cli("install", "--dry-run", *argv)
        self.assertEqual(rc, 0, err)
        return plistlib.loads(out[out.index("<?xml"):out.index("</plist>") + 8].encode()), out + err

    def test_dry_run_prints_an_absolute_plist_and_runs_nothing(self):
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.d)
        with mock.patch.dict(os.environ, {"RL_QWEN4_KV_F16": "1", "HF_TOKEN": "secret"}):
            p, text = self.dry_plist("--", "--qwen4", "models/m.gguf", "--native", "--api-key-file", "key", "--state-dir", "state")
        args, env = p.pop("ProgramArguments"), p.pop("EnvironmentVariables")
        self.assertTrue(args[0].startswith("/") and args[0].endswith("/redlite-qwen4-server"), args)
        self.assertEqual(args[1], str(self.d / "models" / "m.gguf"))
        self.assertEqual(args[args.index("--api-key-file") + 1], str(self.d / "key"))
        self.assertEqual(args[args.index("--state-dir") + 1], str(self.d / "state"))
        self.assertEqual(p, {"Label": "com.redlite.server", "RunAtLoad": True, "KeepAlive": {"SuccessfulExit": False},
                             "ThrottleInterval": 60, "ExitTimeOut": 30, "ProcessType": "Interactive", "Umask": 0o077,
                             "StandardOutPath": str(self.logfile), "StandardErrorPath": str(self.logfile)})
        self.assertEqual((env["PATH"], env["RL_QWEN4_KV_F16"]), (service.AGENT_PATH, "1"))
        self.assertTrue(all(k == "PATH" or k.startswith("RL_") for k in env), env)
        self.assertNotIn(KEY, text)
        self.assertIn(f"$ launchctl {self.enable}\n$ launchctl {self.bootstrap}\n", text)
        self.assertEqual((self.calls(), self.plist.exists(), self.logfile.parent.exists()), ([], False, False))

    def test_install_status_restart_uninstall(self):
        self.assertEqual(self.run_cli("status")[0], 3)
        self.calls()
        rc, out, err = self.run_cli("install", "--", *self.serve)
        self.assertEqual((rc, self.calls()), (0, [f"print {self.target}", self.enable, self.bootstrap]), err)
        self.assertEqual(self.plist.stat().st_mode & 0o777, 0o644)
        self.assertEqual(service.installed_address(), ("127.0.0.1", self.port))
        self.assertNotIn(KEY, self.plist.read_text() + out + err)
        rc, out, _ = self.run_cli("status")
        self.assertEqual(rc, 0)
        self.assertIn('{"status":"ok"}', out)
        with mock.patch.object(service, "health", return_value=None):
            self.assertEqual(self.run_cli("status")[0], 1)
        self.calls()
        self.logfile.write_text("small")
        self.assertEqual((self.run_cli("restart")[0], self.calls()[-1]), (0, f"kickstart -k {self.target}"))
        self.assertFalse(self.logfile.with_name("server.log.1").exists())
        os.truncate(self.logfile, service.LOG_LIMIT + 1)
        self.assertEqual(self.run_cli("restart")[0], 0)
        self.assertEqual(self.logfile.with_name("server.log.1").stat().st_size, service.LOG_LIMIT + 1)
        self.assertEqual((self.run_cli("uninstall")[0], self.plist.exists()), (0, False))
        self.assertIn(f"bootout {self.target}", self.calls())
        self.assertEqual((self.run_cli("uninstall")[0], self.run_cli("restart")[0]), (0, 3))

    def test_install_again_replaces_the_running_service(self):
        self.assertEqual(self.run_cli("install", "--", *self.serve)[0], 0)
        self.calls()
        (self.d / "leaving").touch()   # the first bootstrap after the bootout fails
        self.assertEqual(self.run_cli("install", "--", *self.serve, "--context", "65536")[0], 0)
        self.assertEqual(self.calls(), [f"print {self.target}", f"bootout {self.target}", f"print {self.target}",
                                        self.enable, self.bootstrap, self.bootstrap])
        self.assertIn("65536", plistlib.loads(self.plist.read_bytes())["ProgramArguments"])

    def test_a_service_that_never_answers_is_reported(self):
        with mock.patch.object(service, "health", return_value=None):
            rc, _, err = self.run_cli("install", "--", *self.serve)
        self.assertEqual(rc, 1)
        self.assertIn("redlite service logs", err)

    def test_a_busy_port_is_refused_before_anything_is_written(self):
        for host in ("127.0.0.1", "0.0.0.0"):   # a listener on every interface takes 127.0.0.1 too
            with self.subTest(host=host), socket.socket() as other:
                other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                other.bind((host, self.port))
                other.listen()
                rc, _, err = self.run_cli("install", "--", *self.serve)
                self.assertEqual((rc, self.plist.exists()), (2, False))
                self.assertIn("in use", err)
                self.assertEqual(self.calls(), [f"print {self.target}"])
        self.assertIsNone(service.port_busy("127.0.0.1", self.port))

    @unittest.skipUnless(sys.platform == "darwin", "Linux lets a second SO_REUSEADDR socket bind while nobody listens")
    def test_a_port_held_by_a_loading_server_is_busy(self):
        for held in ("127.0.0.1", "0.0.0.0"):
            for wanted in ("127.0.0.1", "0.0.0.0"):
                with self.subTest(held=held, wanted=wanted), socket.socket() as other:
                    other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    other.bind((held, self.port))   # no listen: redlite-qwen4-server while it loads (B1)
                    self.assertIn("cannot listen on", service.port_busy(wanted, self.port) or "")

    def test_a_key_file_or_loopback_without_one(self):
        bare = self.serve[:-2]
        rc, _, err = self.run_cli("install", "--dry-run", "--", *bare)
        self.assertEqual(rc, 2)
        self.assertIn("--api-key-file FILE", err)
        self.assertNotIn("--api-key-file", self.dry_plist("--no-api-key", "--", *bare)[0]["ProgramArguments"])
        llama = [a for a in bare if a != "--native"] + ["--host", "0.0.0.0"]
        for argv in (llama, [*bare, "--engine-args", "--host", "0.0.0.0"]):   # the engine takes the last --host
            rc, _, err = self.run_cli("install", "--dry-run", "--no-api-key", "--", *argv)
            self.assertEqual(rc, 2, argv)
            self.assertIn("loopback", err)

    def test_llama_cpp_and_keep_awake(self):
        args = self.dry_plist("--keep-awake", "--", *[a for a in self.serve if a != "--native"])[0]["ProgramArguments"]
        self.assertEqual(args[:2], ["/usr/bin/caffeinate", "-s"])
        self.assertTrue(args[2].endswith("/llama-server"), args)
        self.assertEqual(args[args.index("--api-key-file") + 1], str(self.d / "key"))

    def test_what_the_service_does_not_run(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.d)
        for argv, word in (((), "--qwen4"), (("--", "--native"), "--qwen4"), (("--", *self.serve, "--dry-run"), "--dry-run"),
                           (("--", *self.serve, "--engine-args", "--state-dir", "state"), "full path"),
                           (("--", *[a for a in self.serve if a != "--native"], "--state-dir", "state"), "--state-dir"),
                           (("--", *self.serve, "--port", "0"), "port")):
            rc, _, err = self.run_cli("install", *argv)
            self.assertEqual((rc, self.plist.exists()), (2, False), argv)
            self.assertIn(word, err)

    def test_a_protected_folder_is_a_warning(self):
        model = self.d / "home" / "Downloads" / "m.gguf"
        model.parent.mkdir()
        model.write_bytes(b"x")
        self.serve[1] = str(model)
        self.assertIn("a folder macOS protects", self.dry_plist("--", *self.serve)[1])

    def test_health_reads_the_body(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200 if self.path == "/health" else 404)
                self.end_headers()
                self.wfile.write(b'{"status":"ok","loaded":false}')

            def log_message(self, *a):
                pass
        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.assertEqual(REAL_HEALTH("127.0.0.1", srv.server_port), '{"status":"ok","loaded":false}')
        self.assertIsNone(REAL_HEALTH("127.0.0.1", self.port))


if __name__ == "__main__":
    unittest.main()
```

- [ ] 3. Run it: `ImportError` on `service`. Write `redlite/service.py` and `cmd_service`, add the parser. Until green,
  `redlite service install` is run only by these tests. Commit: `dev88: redlite service, a login service for serve --qwen4`.
- [ ] 4. `tests/test_worker.py`, in `StartedServerTests`:

```python
    def test_an_installed_service_is_waited_for(self):
        from redlite import service
        for host in ("127.0.0.1", "0.0.0.0", "::"):   # all of them answer on 127.0.0.1
            with self.subTest(host=host), \
                    mock.patch.object(service, "installed_address", return_value=(host, 8099)), \
                    mock.patch.object(service, "loaded", return_value=True), \
                    mock.patch.object(service, "start", return_value=0) as start, \
                    mock.patch.object(worker, "server_ok", side_effect=[False, False, True]), \
                    mock.patch.object(worker.subprocess, "Popen", side_effect=AssertionError("a second server")), \
                    mock.patch.object(worker.time, "sleep"), mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                self.assertTrue(worker.ensure_server(8099, 1024))
                start.assert_called_once_with()   # a cleanly stopped service is loaded and does not run
                self.assertIn("the login service is loaded for port 8099", err.getvalue())
                self.assertEqual(worker.server_log(8099), service.log_path())
        with mock.patch.object(service, "installed_address", return_value=("127.0.0.1", 8080)), \
                mock.patch.object(service, "loaded") as loaded:
            r, started, _ = self.delegate_with_fake_server()   # another port: started as always, launchd not asked
        self.assertTrue(r["ok"] and len(started) == 1)
        loaded.assert_not_called()
```

  See it fail, add the branch to `ensure_server` right after its first `server_ok` check (`from . import service` inside
  the function; `service.start()`, then at most the `wait` seconds; polls every 2 s; False when they pass), commit:
  `dev88: delegate waits for the login service instead of starting a second server`.
- [ ] 5. SUBAGENT.md, after the stop command of line 37: with the login service installed, `redlite service uninstall`
  stops it for good; a `kill` stops it until the next login, `redlite service restart` or `redlite delegate`.
- [ ] 6. The result page with the hand-test table below, its Result column empty. `ruff`, `make test`, commit.

**Acceptance**
- `PYTHONPATH=. python3 -m unittest tests.test_service tests.test_qwen4 tests.test_worker`: `OK`; `make test`: `OK`.
- On the development Mac this prints `<stdin>: OK`, and `ls ~/Library/LaunchAgents` is the same as before:

```bash
mkdir -p "$DEV88_OUT/B3"
REDLITE_MODELS="$REDLITE_MAIN/models" PATH="$REDLITE_MAIN/.deps/redmetal:$PATH" \
  ./bin/redlite service install --dry-run --no-api-key -- --qwen4 ista-iq3s --native > "$DEV88_OUT/B3/dry_run.txt"
sed -n '/<?xml/,/<\/plist>/p' "$DEV88_OUT/B3/dry_run.txt" | plutil -lint -
```

**Hand tests (the owner starts them; section 6 of the master plan).** They install a login item on a real Mac and load
the model: nothing else on the GPU. Tests 5 and 7 wait for B1. Each gets a line in the result page: date, what happened.

| # | Test | Passes when |
| --- | --- | --- |
| 1 | Install from a checkout under a protected folder, then from a copy outside one | It starts, or the prompt it needs is named; which program the prompt names |
| 2 | `ps -o ppid= -p PID` of the server; `launchctl print` read by eye | Parent is 1; exit timeout 30, interactive |
| 3 | `restart` and `uninstall` during a long prompt, without and with `--keep-awake` | Gone within 30 s, memory back, `shut down cleanly` in the log both ways (`caffeinate` runs the server under the PID launchd knows and is itself its child), and `pmset -g assertions` no longer lists the assertion |
| 4 | `kill -9` the server; then a bad `--engine-args` option | Restarted within 60 s; one try a minute, visible in `logs` |
| 5 | Another program on the port while the service starts; `redlite serve` while it loads and while it runs | One try a minute, each ending in `cannot listen` within a second and without the model's memory (B1); `serve` refuses at once both times (B2) |
| 6 | A request with the screen locked, with the display asleep, after fast user switching | Answers, same decode tok/s in the log |
| 7 | First request after 1 h and after 8 h idle, then under memory pressure; with and without `--idle-unload` | Time to first token, footprint and swap noted |
| 8 | Idle sleep on power with and without `--keep-awake`; on battery; lid closed and opened | A request after wake answers |
| 9 | Restart the Mac | Nothing before login, the server after it |
| 10 | Log out and in | `shut down cleanly`, then started again |
| 11 | The same prompts to the service and to `serve` in a terminal, alternated, three each | Decode within 2 % |
| 12 | From a second machine through Tailscale Serve (B4's recipe) | 401 without the key; a streamed answer after a prompt long enough for pings; `/v1/messages` |
| 13 | `redlite delegate` right after `restart` | It waits, one server process |
| 14 | `make native`, then `restart`; a Homebrew upgrade | No new prompt, or which one |
| 15 | The item's name under Login Items; switch it off, then `status` and `install` | What they print |
| 16 | `kill` the server's PID (a clean stop), wait 2 minutes, then `redlite delegate` | It stays stopped until `delegate`, which starts the service and uses it; one server process |

**Traps**
- A plist that runs `python -m redlite.cli serve` loses SIGTERM; `KeepAlive` true loops on a busy port; launchd's PATH has
  no Homebrew and its directory is `/`. Each has a decision above: do not "simplify" it away.
- The `/health` wait must use the address of the command (`address(cmd)`), not `args.port`: `--engine-args --port N`
  wins, because the engines keep the last value.
- Until B1 is merged, a port taken after the install still costs the native server a full load per try, once a minute.
- `bootout` returns before the process is gone; `bootstrap` right after it can fail with exit 5. Hence the wait and the
  retries.
- `caffeinate -s` holds only on power (man caffeinate): on battery the Mac still sleeps.
- `cli.py:693` reads `RL_QWEN4_KV_F16` only to print it and lets the server inherit it: a plist without it would run at
  another precision than the message says, and refuse the state files.
- The tests patch `cli.NATIVE_MODELS_DIR` with an absolute path; the relative case is the subprocess of step 1.

**Result page.** Create `docs/REDLITE_DEV88_SERVICE.md`: title `# dev88: an always-on local endpoint`, a status line, the
sections "B3. The login service" (commands, plist table, exit codes, the hand tests), "B4", "B1", "B2" (each filled by
its package), "Scope boundary" (tested without a model and without launchd until the hand tests are run; Metal from a
LaunchAgent with a locked screen is not measured; nothing for 24 GiB), "Entries for shared files". CHANGELOG: "`redlite
service install | uninstall | status | restart | logs`: `redlite serve --qwen4` as a login service (launchd)." CLAUDE.md:
`redlite service install [--keep-awake] [--no-api-key] [--dry-run] -- --qwen4 NAME [--native] --api-key-file FILE   # dev88:
a LaunchAgent; uninstall, status, restart, logs`. README, "Stop a server" (229): with the login service installed,
`redlite service uninstall`; a `kill` lasts until the next login or `redlite delegate`.

---

## B4. `setup-pi --base-url`, the Tailscale Serve recipe

**Outcome.** pi on another machine is configured with one command for a server behind an HTTPS address, and the way to
such an address without opening the server to the network is written down.

**Files**
- Modify `redlite/cli.py`: `cmd_setup_pi` (235; the entry at 248, `where` at 267), its parser (946).
- Modify `docs/REDLITE_DEV86_SUBAGENT.md`: after the paragraphs of "**An agent on another machine.**" (207 to 228).
- Test: `tests/test_cli.py`, `SetupPiTests` (127).

**Interfaces**
- Produces: `redlite setup-pi [--qwen4] --base-url URL [--api-key-file FILE] [--context N]`. The signatures of
  `pi_provider` and `pi_provider_qwen4` do not change: `entry["baseUrl"]` is set after they return, like `apiKey`.

**Decisions**
- Trailing slashes are removed; then the URL must start with `http://` or `https://`, have a host and end in `/v1`,
  else exit 2: `--base-url must be the server's http(s) address ending in /v1, for example
  https://MACHINE.TAILNET.ts.net/v1`. It is never completed: a wrong guess would show up only as a 404 inside pi.
- `--base-url` wins over `--host` and `--port`. The output then says `server URL, context N` and leaves out the line
  `start the server: ...`, which would describe the wrong machine.
- The recipe uses placeholders only (`MACHINE`, `TAILNET`, `FILE`).

**Steps**

- [ ] 1. In `SetupPiTests`, in the style of `test_api_key_file_and_host`:

```python
    def test_base_url(self):
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, "PI_CODING_AGENT_DIR": d}
            def setup(*argv):
                return subprocess.run([sys.executable, "-m", "redlite.cli", "setup-pi", *argv], env=env, capture_output=True, text=True)
            for bad in ("https://m.example", "m.example/v1", "ftp://m.example/v1", "https:///v1"):
                out = setup("--qwen4", "--base-url", bad)
                self.assertEqual(out.returncode, 2, bad)
                self.assertIn("ending in /v1", out.stderr)
            self.assertFalse((Path(d) / "models.json").exists())
            for flags, name in ((["--qwen4"], "redlite-qwen4"), ([], "redlite")):
                out = setup(*flags, "--port", "9", "--base-url", "https://m.example/v1/")
                self.assertEqual(out.returncode, 0, out.stderr)
                cfg = json.loads((Path(d) / "models.json").read_text())["providers"][name]
                self.assertEqual(cfg["baseUrl"], "https://m.example/v1")
                self.assertIn("https://m.example/v1", out.stdout)
                self.assertNotIn("start the server", out.stdout)
```

- [ ] 2. See it fail, implement, see it pass with the rest of `SetupPiTests`. Commit: `dev88: setup-pi --base-url`.
- [ ] 3. Add this to `docs/REDLITE_DEV86_SUBAGENT.md`, section 2, after the paragraph that ends "is recorded here.":

````markdown
**From another machine through Tailscale Serve.** The server goes on listening on 127.0.0.1 only; Tailscale, on the same
Mac, offers it over HTTPS to the devices of your own tailnet (HTTPS certificates must be enabled for the tailnet).

```bash
redlite serve --qwen4 ista-iq3s --native --port 8080 --api-key-file ~/.config/redlite/api_key   # or redlite service install
tailscale serve --bg 8080      # App Store build: /Applications/Tailscale.app/Contents/MacOS/Tailscale serve --bg 8080
tailscale serve status         # prints the address, https://MACHINE.TAILNET.ts.net
```

On the other machine, with a copy of the key file:

```bash
redlite setup-pi --qwen4 --base-url https://MACHINE.TAILNET.ts.net/v1 --api-key-file FILE --context 131072
```

An Anthropic client takes the same address without `/v1`. **Keep the key.** Everything that comes through Serve reaches
the server from 127.0.0.1, so its rule that a server beyond loopback needs a key cannot notice; without a key every
device the tailnet lets in could use it. Never use `tailscale funnel` for this port: it publishes it on the internet.
`tailscale serve reset` takes the address away. (Tailscale's pages on
[Serve](https://tailscale.com/docs/features/tailscale-serve) and its
[command line](https://tailscale.com/docs/reference/tailscale-cli/serve).) The provider file is covered by a test; a run
through Serve is not recorded here.
````

- [ ] 4. `ruff`, `make test`, result page, commit: `docs: reaching the Qwen4 server through Tailscale Serve`.

**Acceptance.** `PYTHONPATH=. python3 -m unittest tests.test_cli`: `OK`. `./bin/redlite setup-pi --help` lists
`--base-url`. The recipe holds no real host name, address or path of a user.

**Traps**
- `setup-pi --qwen4` assumes a context of 262144 when none is given, twice the native server's 131072: the recipe names
  `--context`.
- `pi_provider_qwen4` also serves `redlite delegate` (`worker.write_agent_dir`): leave it alone.

**Result page.** Section "B4. Other machines": one sentence and a link to the recipe. CHANGELOG: "`redlite setup-pi
--base-url URL` for a server behind an HTTPS address." CLAUDE.md: `redlite setup-pi [--qwen4] --base-url URL
[--api-key-file FILE]   # dev88: pi on another machine, e.g. through Tailscale Serve (docs/REDLITE_DEV86_SUBAGENT.md)`.
