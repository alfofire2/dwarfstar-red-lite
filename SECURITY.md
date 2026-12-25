# Security

## Reporting a problem

Report a security problem through GitHub's private vulnerability reporting:
<https://github.com/alfofire2/dwarfstar-red-lite/security/advisories/new> (the repository's Security tab, "Report a
vulnerability"). Do not open a public issue for it. Say which version (`redlite --version`), which command or server,
and how to reproduce it. No response time is promised. Fixes go into the next release; only the latest release is
supported.

## What runs with what rights

- `redlite serve`, `redlite-server` and `redlite-qwen4-server` listen on 127.0.0.1 unless `--host` says otherwise. The
  native servers speak plain HTTP: do not expose a server to a network you do not trust.
- On `redlite-server` and `redlite-qwen4-server`, `--api-key-file FILE` makes every request but the health check
  (`GET /health`, `/v1/health`) need the key. llama-server, which `redlite serve --qwen4` runs without `--native`, takes
  the same file and also leaves its web UI pages open without the key. Without a key file, anyone who reaches the port
  can use the model.
- The native servers do not check a request's `Origin` or `Host`, so without a key a web page open in a browser on the
  same Mac may send them requests (read in the code, not tried in a browser). Use a key file on 127.0.0.1 too.
- llama-server given a key file that holds no key serves without one, and release 0.11.0 lets such a file through. On
  `main`, `redlite` refuses it before a server starts.
- `redlite serve --qwen4 --native` refuses a non-loopback `--host` without a key, and so does
  `redlite service install`. The first check does not see a `--host` passed after `--engine-args`: the server then
  only prints a warning. The other `redlite serve` modes do not refuse.
- `redlite delegate` lets the local model edit files and run commands through pi, with your user's rights. `--cwd`
  is where it starts, not a sandbox: its commands can read and change anything your user can.
- llama.cpp, pi and the models that others publish are third-party: report their problems to their projects.
