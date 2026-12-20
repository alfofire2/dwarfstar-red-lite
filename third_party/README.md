# Third-party runtime policy

Dependencies are intentionally not vendored into this archive. `bootstrap_macos.sh`
clones exact commits so a build is reproducible and upstream license histories remain
intact.

Pinned on 2026-09-02:

- llama.cpp: `7798007a29a90e3053e799394da48cf53a2f8e0f`
- oversized-moe-runtime: `18815840f02bd860c2cbb5c6f0ff89e97a837229`

Pinned on 2026-12-10, for Qwen4-35B-A3B only (`scripts/bootstrap_qwen4.sh`, `redlite serve --qwen4`):

- llama.cpp: `3a4d30417d94d6856b60ea3fcf9d4817dd512c58` in `.deps/llama.cpp-qwen4`. The commit above predates the
  `qwen4exp` architecture and stays the oracle for Qwen3-Next.

If you update a pin, rerun the functional and memory tests on actual Apple Silicon
before claiming the configuration is validated.
