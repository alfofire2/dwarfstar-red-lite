# Installing Red Lite

This page was part of the [README](../README.md).

The formula installs prebuilt binaries but has no Homebrew bottle, so Homebrew treats it as a source build and asks
for Command Line Tools that support your macOS. On 2026-12-21, on an M4 Max with macOS 27.0.1 whose Command Line
Tools were older than the system, `brew install redlite` fetched the 0.10.0 tarball, verified its checksum, then
stopped with "Your Command Line Tools (CLT) does not support macOS 27". The fix is Homebrew's: update the Command Line
Tools from Software Update, or reinstall them with `xcode-select --install`.

**Without Homebrew: the release tarball** (the same binaries and launcher; Python 3.10 or later for the launcher).
Download `redlite-0.11.0-macos-arm64.tar.gz` and its `.sha256` from the
[release page](https://github.com/alfofire2/dwarfstar-red-lite/releases/latest), then:

```bash
shasum -a 256 -c redlite-0.11.0-macos-arm64.tar.gz.sha256
tar -xzf redlite-0.11.0-macos-arm64.tar.gz
xattr -dr com.apple.quarantine redlite-0.11.0-macos-arm64   # only if macOS refuses to run a binary
export PATH="$PWD/redlite-0.11.0-macos-arm64/bin:$PATH"     # the native binaries
alias redlite="PYTHONPATH=$PWD/redlite-0.11.0-macos-arm64/python python3 -m redlite.cli"   # the launcher
python3 -m venv ~/.redlite/venv && ~/.redlite/venv/bin/pip install -U huggingface_hub
export PATH="$HOME/.redlite/venv/bin:$PATH"   # redlite download calls hf
redlite doctor
```

To keep the first `export` and the `alias`, put them in `~/.zshrc` with the folder's full path in place of `$PWD`; the
venv's `export` is only for a shell that runs `redlite download`, and kept there it would put the venv's `python3` and
`pip` ahead of your own. Models
go to `~/.redlite/models` (`REDLITE_MODELS` changes it). `INSTALL.md` in the tarball says the same.

**From source:**

```bash
git clone https://github.com/alfofire2/dwarfstar-red-lite && cd dwarfstar-red-lite
make native                     # builds .deps/redmetal/ and runs the model-free self-tests
python3 -m pip install -U huggingface_hub && ./bin/redlite download 24gb --dir models   # the Red Lite F2 mix (dev58)

M=models/Qwen3-Next-80B-A3B-Instruct-RedLite-F2.gguf   # or Bartowski's: redlite download bartowski-24gb
.deps/redmetal/redlite-generate $M --prompt "Explain in one sentence why the sky is blue." --stats
./bin/redlite chat --stats      # persistent terminal chat; /reset, /help, /quit; Ctrl-C stops an answer
./bin/redlite serve --native $M --port 8080    # /v1/chat/completions (OpenAI: SSE, tool calling), /v1/messages (Anthropic), /v1/models
./bin/redlite serve --native $M --parallel 2   # dev56: two requests at once, decoded in one pass (every expert resident)
.deps/redmetal/redlite-engine info $M          # layout, and the cache that holds every expert of this file
```
