from __future__ import annotations

import argparse
import ipaddress
import json
import os
import platform
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
from urllib.parse import urlsplit

from . import __version__
from .hardware import GIB, _sysctl, detect, gpu_wired_limit_mib
from .model_catalog import VARIANTS, resolve_variant
from .planner import (NATIVE_WORKING_SET_FRACTION, QWEN4_DIR, QWEN4_MTP_FILE, native_defaults, native_mtp_max_context,
                      native_plan_context, plan_for,
                      qwen4_context, qwen4_models, qwen4_table, resolve_qwen4_model, select_coder_model,
                      select_native_model, select_qwen4_model, select_qwen4_native_model)
from .runner import (QWEN4_LLAMA_ENV, QWEN4_MODEL_ID, ROOT, engine_status, qwen4_native_server_cmd, qwen4_server_cmd,
                     run_bench, run_completion, run_native_chat, run_native_server, run_qwen4_server, run_server)
from .telemetry import snapshot
from .benchmark import run_sweep

# dev57: models next to the code in a source checkout, else in ~/.redlite/models (Homebrew / pip installs);
# REDLITE_MODELS overrides both
NATIVE_MODELS_DIR = Path(os.environ.get("REDLITE_MODELS") or (
    ROOT / "models" if (ROOT / "pyproject.toml").is_file() else Path.home() / ".redlite" / "models")).expanduser().absolute()
DEFAULT_NATIVE_MODEL = NATIVE_MODELS_DIR / "Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf"


def _die(msg: str, code: int = 2) -> None:
    print(f"redlite: {msg}", file=sys.stderr)
    raise SystemExit(code)


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _open_host(host: str, key: str | None, extra: list[str], flags: tuple = ("--api-key-file",)) -> str | None:
    """dev88: the host the server takes (the last --host, also one inside --engine-args) when it would answer anyone
    there: not loopback, and no key given by serve or by one of `flags` among the engine arguments. Else None."""
    from .service import address
    host = address(["", "--host", host, *extra])[0]
    keyed = key or any(a.split("=")[0].replace("_", "-") in flags for a in extra)
    return None if keyed or _loopback(host) else host


def _warn_open_host(host: str | None) -> None:
    if host:
        print(f"[redlite] warning: this server on {host} answers anyone who reaches it: add --api-key-file FILE, or keep "
              "--host 127.0.0.1", file=sys.stderr)


KEY_FILE_LIMIT = 4096


def _is_api_key_flag(arg: str) -> bool:
    """--api-key, or a short form argparse would read as --api-key-file, with or without =VALUE."""
    flag = arg.split("=")[0].replace("_", "-")
    return flag.startswith("--api") and "--api-key".startswith(flag)


def _check_key_file(path) -> str:
    """dev88: the resolved path of a key file that every engine reads the same way, or one line saying why it is not
    one (never its content). llama-server takes every line that is not empty or a `#` comment as a key, trims nothing
    and serves without authentication when none is left; the native servers take the first line."""
    f = Path(path)

    def bad(why: str) -> None:
        _die(f"API key file {f} {why}")

    if not f.exists():
        _die(f"API key file not found: {f}")
    if not f.is_file():
        bad("is not a regular file")
    try:
        with f.open("rb") as h:
            data = h.read(KEY_FILE_LIMIT + 1)
    except OSError as e:
        bad(f"cannot be read: {e.strerror}")
    first, *rest = data.split(b"\n")
    if len(data) > KEY_FILE_LIMIT:
        bad(f"is larger than {KEY_FILE_LIMIT} bytes")
    if not first:
        bad("has an empty first line: the key is the first line")
    if b"\r" in first:
        bad("has a carriage return: save it with Unix line endings")
    if first != first.strip():
        bad("has blanks around the key on its first line")
    if len(first) > 512:
        bad("has a first line longer than 512 bytes")
    if not all(0x21 <= b <= 0x7E for b in first):
        bad("has a first line with a blank or a byte that is not visible ASCII")
    if first.startswith(b"#"):
        bad("has a first line that starts with #, which llama-server reads as a comment")
    if any(rest):
        bad("holds more than the key on its first line: llama-server would take every line as a key")
    return str(f.resolve())


def _check_key_files(argv: list[str]) -> None:
    """Every --api-key-file in engine arguments, which reach the server without passing argparse."""
    for i, arg in enumerate(argv):
        if arg.replace("_", "-") == "--api-key-file":   # llama-server reads a _ in an option's name as -
            if i + 1 >= len(argv):
                _die("--api-key-file needs a file")
            _check_key_file(argv[i + 1])


def _api_key_file(args) -> str | None:
    """serve --api-key-file: checked here so a wrong file fails before a model loads; the server reads the key."""
    value = getattr(args, "api_key_file", None)
    if value is None:   # "" is an unset shell variable, not "no key": it is refused below
        return None
    return _check_key_file(Path(value).expanduser())


def _require_apple(hw) -> None:
    if not hw.is_apple_silicon:
        _die(f"Apple Silicon required (detected {hw.system}/{hw.machine}).")


def cmd_doctor(args) -> int:
    hw = detect(ROOT)
    status = engine_status()
    mem = snapshot() if hw.is_apple_silicon else None
    mac = (platform.mac_ver()[0] or None) if platform.system() == "Darwin" else None
    macos_supported = int(mac.split(".")[0]) >= 14 if mac else None   # the minimum of the released binaries
    out = {
        "version": __version__,
        "apple_silicon": hw.is_apple_silicon,
        "system": hw.system,
        "machine": hw.machine,
        "chip": hw.chip,
        "macos": mac,
        "macos_supported": macos_supported,
        "ram_gib": round(hw.ram_gib, 2),
        "logical_cpus": hw.logical_cpus,
        "performance_cpus": hw.perf_cpus,
        "free_disk_gib": round(hw.free_disk_gib, 2),
        "memory": mem.to_dict() if mem else None,
        "dependencies": {
            "git": shutil.which("git") is not None,
            "cmake": shutil.which("cmake") is not None,
            "xcode_clang": shutil.which("clang") is not None,
            "hf": shutil.which("hf") is not None or shutil.which("huggingface-cli") is not None,
            "pi": shutil.which("pi") is not None,   # dev86: the coding agent `redlite delegate` drives (optional)
        },
        "engines": status,
        "worker_skill": worker_skill_status(),
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"DwarfStar Red Lite {__version__}")
        print(f"Apple Silicon : {'YES' if hw.is_apple_silicon else 'NO'}")
        print(f"Chip          : {hw.chip}")
        if platform.system() == "Darwin":   # for bug reports (the macOS 27.0.1 GPU-driver panics, docs/WHAT_DID_NOT_WORK.md)
            print(f"macOS         : {platform.mac_ver()[0]} ({_sysctl('hw.model') or 'unknown model'})")
        if macos_supported is False:
            print(f"WARNING       : macOS {mac} is older than 14: the released binaries and the Homebrew formula need "
                  "macOS 14 or later")
        print(f"RAM           : {hw.ram_gib:.2f} GiB")
        print(f"Perf CPUs     : {hw.perf_cpus}")
        print(f"Free SSD      : {hw.free_disk_gib:.1f} GiB")
        if mem:
            fp = f"{mem.free_percent}%" if mem.free_percent is not None else "unknown"
            sw = f"{mem.swap_used_gib:.2f} GiB" if mem.swap_used_gib is not None else "unknown"
            print(f"Memory free % : {fp}")
            print(f"Swap used     : {sw}")
        wired = gpu_wired_limit_mib()
        boot = GPU_LIMIT_DAEMON.is_file()
        print(f"GPU limit     : {f'{wired} MiB (iogpu.wired_limit_mb, ' + ('set at every boot by ' + str(GPU_LIMIT_DAEMON) if boot else 'until reboot') + ')' if wired else 'macOS default'}")
        _print_gpu_advice(hw, wired)
        for k, v in out["dependencies"].items():
            print(f"{k:13}: {'OK' if v else 'MISSING'}")
        width = max(map(len, status))
        for k, v in status.items():
            print(f"{k:{width}}: {'READY' if v else 'NOT BUILT'}")
        skill = [f"{where}{'' if state == 'current' else ' (older copy: run redlite setup-claude-code again)'}"
                 for where, state in out["worker_skill"].items() if state]
        print(f"worker skill  : {', '.join(skill) if skill else 'not installed (redlite setup-claude-code)'}")
    return 0 if hw.is_apple_silicon else 1


def worker_skill_status() -> dict[str, str | None]:
    """dev86: the redlite-worker skill in ~/.claude (global) and in ./.claude (this project): "current" when it equals
    this checkout's copy, "outdated" when it differs, None when absent."""
    source = CLAUDE_SKILL.read_text() if CLAUDE_SKILL.is_file() else None
    out = {}
    for where, base in (("global", Path.home()), ("project", Path.cwd())):
        f = base / ".claude" / "skills" / "redlite-worker" / "SKILL.md"
        out[where] = None if not f.is_file() else "current" if source is None or f.read_text() == source else "outdated"
    return out


def cmd_pressure(args) -> int:
    hw = detect(ROOT)
    _require_apple(hw)
    mem = snapshot()
    if args.json:
        print(json.dumps(mem.to_dict(), indent=2))
    else:
        print(f"memory free % : {mem.free_percent if mem.free_percent is not None else 'unknown'}")
        print(f"swap used     : {mem.swap_used_gib:.2f} GiB" if mem.swap_used_gib is not None else "swap used     : unknown")
        print(f"swap total    : {mem.swap_total_gib:.2f} GiB" if mem.swap_total_gib is not None else "swap total    : unknown")
    return 0


def _make_plan(args):
    hw = detect(Path(args.model).parent)
    _require_apple(hw)
    try:
        plan = plan_for(hw, args.model, args.context, args.mode)
    except (FileNotFoundError, ValueError) as e:
        _die(str(e))
    return hw, plan


def _print_plan(plan) -> None:
    print(f"mode             : {plan.mode}")
    print(f"status           : {plan.status}")
    print(f"model            : {plan.model_gib:.2f} GiB")
    print(f"unified RAM      : {plan.ram_gib:.2f} GiB")
    print(f"resident budget  : {plan.resident_budget_gib:.2f} GiB")
    print(f"headroom         : {plan.headroom_gib:+.2f} GiB")
    print(f"context          : {plan.context}")
    print(f"threads          : {plan.threads}")
    print(f"batch/ubatch     : {plan.batch}/{plan.ubatch}")
    print(f"budget pass      : {'YES' if plan.safe else 'NO'}")
    print(f"reason           : {plan.reason}")


def cmd_plan(args) -> int:
    _, plan = _make_plan(args)
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        _print_plan(plan)
    return 0 if plan.safe else 3


def cmd_bootstrap(args) -> int:
    hw = detect(ROOT)
    _require_apple(hw)
    script = ROOT / "scripts" / "bootstrap_macos.sh"
    env = os.environ.copy()
    if args.jobs:
        env["REDLITE_JOBS"] = str(args.jobs)
    return subprocess.call([str(script)], cwd=ROOT, env=env)


def _hf_binary() -> list[str]:
    if shutil.which("hf"):
        return ["hf", "download"]
    if shutil.which("huggingface-cli"):
        return ["huggingface-cli", "download"]
    _die("Hugging Face CLI not found. Install: brew install hf (or python3 -m pip install -U huggingface_hub)")


SERVER_MODEL_ID = "qwen3-next-80b-a3b-redlite"   # the id redlite-server reports in /v1/models
AGENT_TEMPERATURE = 0.3                          # dev63: setup-pi's sampling temperature for agent loops


def pi_provider(port: int, context: int, host: str = "127.0.0.1") -> dict:
    """dev61: the pi coding agent's provider entry for a local redlite-server (docs/REDLITE_DEV60_CODING_AGENT.md)."""
    return {
        "baseUrl": f"http://{host}:{port}/v1", "api": "openai-completions", "apiKey": "redlite",
        "compat": {"supportsDeveloperRole": False, "supportsReasoningEffort": False, "supportsStore": False,
                   "supportsStrictMode": False, "maxTokensField": "max_tokens"},
        "models": [{"id": SERVER_MODEL_ID, "name": "Red Lite (local)", "reasoning": False, "input": ["text"],
                    "contextWindow": context, "maxTokens": min(4096, context // 4),
                    # dev63: the 2-bit Qwen3-Coder-Next looped 4 times in 36 agent sessions at temperature >= 0.7 and
                    # never at 0.3 (M4 Pro, repo suite); pi sends this with every request
                    "samplingParams": {"temperature": AGENT_TEMPERATURE},
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}],
    }


def pi_provider_qwen4(port: int, context: int, host: str = "127.0.0.1") -> dict:
    """dev86: pi's provider entry for `redlite serve --qwen4` (llama-server). Qwen4 thinks by default; its template
    knows the efforts off, low, high and xhigh (the server answers 400 to any other), so pi's other levels are
    disabled. Sampling is Qwen's recommendation for each mode."""
    return {
        "baseUrl": f"http://{host}:{port}/v1", "api": "openai-completions", "apiKey": "redlite",
        "compat": {"supportsDeveloperRole": False, "supportsStore": False, "supportsStrictMode": False,
                   "supportsReasoningEffort": True, "thinkingFormat": "openai", "maxTokensField": "max_tokens"},
        "models": [{"id": QWEN4_MODEL_ID, "name": "Qwen4-35B-A3B (Red Lite, local)", "reasoning": True,
                    "thinkingLevelMap": {"off": "off", "minimal": None, "low": "low", "medium": None, "high": "high",
                                         "xhigh": "xhigh", "max": None},
                    "input": ["text"], "contextWindow": context, "maxTokens": min(32768, context // 4),
                    "samplingParams": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                    "samplingParamsByThinkingLevel": {"off": {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}},
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}],
    }


def pi_key_command(path: str | Path) -> str:
    """pi's apiKey for a key file: a command pi runs at request time (it trims the output)."""
    return "!head -n 1 " + shlex.quote(str(path))


def cmd_setup_pi(args) -> int:
    """Adds (or updates) the "redlite" provider in pi's models.json; other providers are kept."""
    qwen4 = getattr(args, "qwen4", False)
    name = "redlite-qwen4" if qwen4 else "redlite"
    context = args.context or (262144 if qwen4 else 65536)
    base = None
    if args.base_url is not None:   # never completed: a wrong guess would show only as a 404 inside pi
        base = args.base_url.rstrip("/")
        try:
            url = urlsplit(base)
            url.port   # raises on a port that is not one
            good = bool(url.hostname) and url.path.endswith("/v1") and not url.query and not url.fragment
        except ValueError:   # also an unclosed [ of an IPv6 address
            good = False
        if not (good and base.startswith(("http://", "https://")) and base.endswith("/v1") and not any(map(str.isspace, base))):
            _die("--base-url must be the server's http(s) address ending in /v1, for example "
                 "https://MACHINE.TAILNET.ts.net/v1")
    agent_dir = Path(os.environ.get("PI_CODING_AGENT_DIR") or Path.home() / ".pi" / "agent").expanduser()
    path = agent_dir / "models.json"
    config = {}
    if path.is_file():
        try:
            config = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            _die(f"{path} is not valid JSON ({e}); fix or move it, then run redlite setup-pi again")
    entry = (pi_provider_qwen4 if qwen4 else pi_provider)(args.port, context, args.host)
    if base:
        entry["baseUrl"] = base
    key_note = ""
    if args.api_key_file:   # pi runs the command at request time and trims its output: the key never enters models.json
        key = Path(args.api_key_file).expanduser().resolve()
        if not key.is_file():
            _die(f"API key file not found: {key}")
        entry["apiKey"] = pi_key_command(key)
        key_note = f" --api-key-file {shlex.quote(str(key))}"
    config.setdefault("providers", {})[name] = entry
    agent_dir.mkdir(parents=True, exist_ok=True)
    # models.json may hold other providers' API keys: keep the file's permissions, and create it private (0600)
    mode = path.stat().st_mode & 0o777 if path.is_file() else 0o600
    tmp = path.with_suffix(".json.tmp")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(config, indent=2) + "\n")
    os.chmod(tmp, mode)   # the umask may have narrowed it
    tmp.replace(path)
    where = f"server {base or f'http://{args.host}:{args.port}'}, context {context}{', API key from ' + args.api_key_file if key_note else ''}"
    if qwen4:
        print(f"pi provider \"{name}\" written to {path} ({where}, thinking on)")
        if not base:   # the line would describe this machine, not the server's
            print(f"start the server:  redlite serve --qwen4 --context {context} --port {args.port}{key_note}")
        print(f"then:              pi --provider {name} --model {QWEN4_MODEL_ID}")
        return 0
    print(f"pi provider \"redlite\" written to {path} ({where}, temperature {AGENT_TEMPERATURE})")
    if not base:
        print(f"start the server:  redlite serve --native --coder --context {context} --port {args.port}{key_note}")
    print(f"then:              pi --provider redlite --model {SERVER_MODEL_ID}")
    return 0


def cmd_download(args) -> int:
    try:
        v = resolve_variant(args.variant)
    except ValueError as e:
        _die(str(e))
    dest = (Path(args.dir).expanduser() / v.subdir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [*_hf_binary(), v.repo, v.filename, *v.extra_files, "--local-dir", str(dest)]
    print(f"variant : {v.key} ({v.nominal_gb:.1f} GB, quality={v.quality})")
    print("command :", " ".join(cmd))
    if (v.filename.endswith("-00001-of-00002.gguf") and not v.extra_files
            and qwen4_table(dest / v.filename, Path(args.dir).expanduser()) is None):
        print("note    : this build comes without its n-gram table (part 2); get one with: redlite download qwen4-table")
    if args.dry_run:
        return 0
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        print("\nDownload interrupted. Re-run the same command to resume from the Hugging Face cache.", file=sys.stderr)
        return 130


def cmd_models(args) -> int:
    if args.json:
        variants = []
        for v in VARIANTS.values():
            variants.append({
                "key": v.key,
                "repo": v.repo,
                "filename": v.filename,
                "nominal_gb": v.nominal_gb,
                "quality": v.quality,
                "recommended_mode": v.recommended_mode
            })
        print(json.dumps(variants, indent=2))
        return 0
    
    width = max(len(k) for k in VARIANTS)
    print(f"{'variant':{width}} {'approx GB':>9}   {'quality':20} default mode")
    for v in VARIANTS.values():
        print(f"{v.key:{width}} {v.nominal_gb:9.2f}   {v.quality:20} {v.recommended_mode}")
    return 0


def cmd_run(args) -> int:
    _, plan = _make_plan(args)
    _print_plan(plan)
    if not plan.safe and not args.force:
        _die("Plan rejected by safety budget. Use --force only if you accept macOS memory pressure/OOM risk.", 3)
    if plan.status == "CRITICAL" and not args.quiet_warning:
        print("[redlite] warning: CRITICAL resident margin; close memory-heavy apps and monitor 'redlite pressure'.")
    return run_completion(args.model, plan, args.prompt, args.tokens, args.extra, args.dry_run, args.single_turn)


def _mtp_for(model, cache_mib, args, quiet: bool = False) -> str | None:
    """dev45: pass the MTP head when it applies (full residency, Instruct file, head present); --no-mtp disables"""
    from .planner import native_mtp_file
    head = native_mtp_file(model, cache_mib, disabled=getattr(args, "no_mtp", False),
                           ram_bytes=detect(Path(model).parent).ram_bytes, wired_mib=gpu_wired_limit_mib())
    if head and not quiet:
        print(f"[redlite] MTP speculative decoding with {head.name} (same output as plain decoding; --no-mtp disables)")
    return str(head) if head else None


GPU_LIMIT_DAEMON = Path("/Library/LaunchDaemons/com.redlite.gpulimit.plist")   # dev55b: sets the limit at boot


def _gpu_limit_need(hw, model=None) -> tuple[int, int | None] | None:
    """dev51: (GPU limit full residency needs, the same with MTP when its head is in models/) on a Mac below 40 GiB
    where it fits under RAM - 2 GiB; None otherwise. `model` defaults to the first small native model in models/."""
    from .planner import NATIVE_MTP_FILE, NATIVE_SMALL_MODELS, native_full_residency_mib, native_residency
    if model is None:
        model = next((NATIVE_MODELS_DIR / n for n in NATIVE_SMALL_MODELS if (NATIVE_MODELS_DIR / n).is_file()), None)
    if hw.ram_gib >= 40 or model is None:
        return None
    res = native_residency(model)
    if res is None:
        return None
    need = native_full_residency_mib(res)
    head = NATIVE_MODELS_DIR / NATIVE_MTP_FILE
    need_mtp = native_full_residency_mib(res, mtp=True) if head.is_file() else None
    if need > hw.ram_bytes / (1024 * 1024) - 2048:
        return None
    return need, need_mtp


def _no_gpu_limit_reason(hw) -> str:
    """dev82: why `redlite gpu-limit` has nothing to set on this Mac"""
    from .planner import NATIVE_SMALL_MODELS, native_full_residency_mib, native_residency
    if hw.ram_gib >= 40:
        return "No GPU limit to set: on a Mac with 40 GiB or more every expert stays resident at the default limit."
    model = next((NATIVE_MODELS_DIR / n for n in NATIVE_SMALL_MODELS if (NATIVE_MODELS_DIR / n).is_file()), None)
    res = native_residency(model) if model else None
    if res is None:
        return f"No GPU limit to set: no 24 GiB native model in {NATIVE_MODELS_DIR} (redlite download 24gb)."
    return (f"No GPU limit to set: every expert of {model.name} needs {native_full_residency_mib(res)} MiB, more than this "
            f"Mac's {hw.ram_gib:.0f} GiB leave after 2 GiB for macOS. Red Lite streams the experts from the SSD here "
            "(bounded expert cache).")


def _small_mac_note(hw) -> None:
    """dev82: below the 24 GiB target (e.g. 16 GB Macs, issue #80) the runtime works but nothing is validated"""
    if hw.ram_gib < 23:
        print(f"[redlite] note: {hw.ram_gib:.0f} GiB is below Red Lite's 24 GiB target. If macOS swaps, try --cache-mib 2048 "
              "and a context of 8K or less.")


def _print_gpu_advice(hw, wired: int) -> None:
    """dev51: on Macs where full residency does not fit by default, the GPU limit that would allow it."""
    target = _gpu_limit_need(hw)
    if target is None:
        return
    need, need_mtp = target
    print(f"Full residency: needs a GPU limit of {need} MiB"
          + (f" ({need_mtp} MiB with MTP)" if need_mtp else "")
          + f"; now {'OK' if wired >= need else 'not enabled'}")
    if wired < need:
        print("  enable until reboot: redlite gpu-limit   (at every boot: redlite gpu-limit --boot)")


def _gpu_limit_tip(hw, model, cache_mib) -> None:
    """dev79: with a bounded cache on a Mac where a raised GPU limit would hold every expert, say how to raise it"""
    from .planner import native_residency
    if _full_residency(native_residency(model), cache_mib):
        return
    target = _gpu_limit_need(hw, model)
    if target is not None and gpu_wired_limit_mib() < target[0]:
        print("[redlite] tip: `redlite gpu-limit` raises the GPU memory limit so every expert stays resident "
              "(on a 24 GiB M4 Pro, 36 -> 59 tok/s)")


def _half_kv_makes_full(hw, model, context) -> bool:
    """dev83: the float KV cache keeps full residency out at this context and the half one lets it in (a 24 GiB Mac
    at the raised GPU limit with a 64K agent window: agent decode 35-51 against 17-25 tok/s on the M4 Pro, dev80)"""
    import os
    from .planner import native_residency
    res = native_residency(model)
    if res is None or native_defaults(hw.ram_bytes, model, gpu_wired_limit_mib(), context).full_residency:
        return False
    os.environ["RL_KV_F16"] = "1"   # the choice the planner makes with the half cache
    try:
        return native_defaults(hw.ram_bytes, model, gpu_wired_limit_mib(), context).full_residency
    finally:
        del os.environ["RL_KV_F16"]


GPU_LIMIT_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.redlite.gpulimit</string>
  <key>ProgramArguments</key>
  <array><string>/usr/sbin/sysctl</string><string>iogpu.wired_limit_mb={mib}</string></array>
  <key>RunAtLoad</key><true/>
</dict></plist>
"""


def cmd_gpu_limit(args) -> int:
    """dev79: raise macOS's GPU memory limit (iogpu.wired_limit_mb) to what full residency needs, with sudo; --boot also
    installs the LaunchDaemon of dev55b, --off restores the macOS default and removes it. A ceiling, not a reservation."""
    import tempfile
    hw = detect(NATIVE_MODELS_DIR)
    _require_apple(hw)
    daemon_cmds = [["sudo", "launchctl", "bootout", "system/com.redlite.gpulimit"], ["sudo", "rm", "-f", str(GPU_LIMIT_DAEMON)]]
    if args.off:
        cmds = [["sudo", "/usr/sbin/sysctl", "iogpu.wired_limit_mb=0"]] + (daemon_cmds if GPU_LIMIT_DAEMON.is_file() else [])
        plist = None
    else:
        target = args.mib
        if target is None:
            need = _gpu_limit_need(hw)
            if need is None:
                _die(_no_gpu_limit_reason(hw) + " Pass --mib N to set one anyway.")
            target = need[1] or need[0]
            now = gpu_wired_limit_mib()
            if now >= target and (not args.boot or GPU_LIMIT_DAEMON.is_file()):
                print(f"[redlite] GPU limit already {now} MiB, enough for every expert (needs {target}); nothing to do")
                return 0
        if target < 1024:
            _die(f"--mib {target}: give the limit in MiB (redlite gpu-limit --off restores the macOS default)")
        if target >= hw.ram_bytes / (1024 * 1024) - 2048:
            _die(f"{target} MiB leaves less than 2 GiB of RAM to macOS; refusing.")
        cmds = [["sudo", "/usr/sbin/sysctl", f"iogpu.wired_limit_mb={target}"]]
        plist = GPU_LIMIT_PLIST.format(mib=target) if args.boot else None
        print(f"[redlite] GPU memory limit {target} MiB: a ceiling, the memory stays free for other apps when Red Lite "
              "is not running", flush=True)
    if plist is not None:
        tmp = Path(tempfile.mkdtemp()) / "com.redlite.gpulimit.plist"
        tmp.write_text(plist)
        cmds += ([daemon_cmds[0]] if GPU_LIMIT_DAEMON.is_file() else []) + [
            ["sudo", "install", "-m", "644", "-o", "root", "-g", "wheel", str(tmp), str(GPU_LIMIT_DAEMON)],
            ["sudo", "launchctl", "bootstrap", "system", str(GPU_LIMIT_DAEMON)]]
    for c in cmds:
        print("$ " + " ".join(c), flush=True)
        if args.dry_run:
            continue
        r = subprocess.run(c)
        if r.returncode != 0 and c[2] != "bootout":   # bootout of a daemon that is not loaded is not an error
            _die(f"command failed ({r.returncode}): {' '.join(c)}")
    if not args.dry_run:
        now = gpu_wired_limit_mib()
        print(f"[redlite] GPU limit now {f'{now} MiB' if now else 'the macOS default'}"
              + ("" if args.off else ", set again at every boot" if GPU_LIMIT_DAEMON.is_file() else ", until the next reboot"))
    return 0


ROUTE_CACHE_BIAS_DEFAULT = "0.5"


def _gpu_tuning(model, cache_mib, args, context: int):
    """dev55: (prefill chunk, MTP head) for this run. Under a raised GPU limit at full residency the chunk and MTP are
    chosen so the measured need (planner.native_full_residency_mib) fits; otherwise the defaults stand."""
    from .planner import native_gpu_plan, native_residency
    head = _mtp_for(model, cache_mib, args, quiet=True)
    wired = gpu_wired_limit_mib()
    res = native_residency(model)
    full = _full_residency(res, cache_mib)
    batch = args.batch
    parallel = getattr(args, "parallel", 1) or 1
    where = f"context {args.context or 4096}" + (f", {parallel} parallel requests" if parallel > 1 else "")
    if wired > 0 and full and batch is None:
        plan = native_gpu_plan(res, wired, context, head is not None)
        if plan is not None:
            batch, use_mtp = plan
            if head and not use_mtp:
                print(f"[redlite] MTP off: it does not fit the GPU limit ({wired} MiB) at {where}")
                head = None
            if batch != 2048:
                print(f"[redlite] prefill chunks of {batch} tokens to fit the GPU limit ({wired} MiB) at {where}")
    if wired == 0 and full and head:   # dev64: at the default limit, MTP must fit the RAM rule at this context too
        from .planner import native_full_residency_fits
        if not native_full_residency_fits(detect(Path(model).parent).ram_bytes, res, 0, context, mtp=True):
            print(f"[redlite] MTP off: with it, {Path(model).name} at {where} is above "
                  f"{NATIVE_WORKING_SET_FRACTION:.0%} of RAM")
            head = None
    if head:
        print(f"[redlite] MTP speculative decoding with {Path(head).name} (same output as plain decoding; --no-mtp disables)")
    return batch, head


def _kv_env(args, hw, model, context) -> None:
    """dev75: --kv f16 stores the native KV cache as half (RL_KV_F16=1 for the binary and the planner): half the
    context memory, +9 % decode at 32K and +13 % at 64K on the M4 Max (dev74). dev83: with no --kv (and no --cache-mib)
    it is chosen only where it is what lets every expert stay resident; elsewhere the float cache stays the default.
    At 32K its logits differ from the float cache's by a mean KL of 0.004, 50x less than two 2-bit files (dev81)."""
    import os
    kv = getattr(args, "kv", None)
    if kv == "f16":
        os.environ["RL_KV_F16"] = "1"
    elif kv == "f32":
        os.environ.pop("RL_KV_F16", None)
    elif os.environ.get("RL_KV_F16") != "1" and args.cache_mib is None and _half_kv_makes_full(hw, model, context):
        os.environ["RL_KV_F16"] = "1"
        print(f"[redlite] half-precision KV cache: with it every expert stays resident at context {context} "
              "(--kv f32 keeps the float cache)")
        return
    if os.environ.get("RL_KV_F16") == "1":
        print("[redlite] half-precision KV cache (half the context memory; outputs can differ slightly from the float cache)")


def _lookup_for(model, cache_mib, mtp, args) -> bool:
    """dev70: prompt lookup speculation when there is no MTP head (Qwen3-Coder-Next), same output; --no-lookup disables.
    Every expert resident: +15-25 % decode in coding-agent sessions on the M4 Max. dev72: with a bounded cache too (the
    verify loads both rows' experts), which needs exact routing: +7-10 % over cache-aware routing on the M4 Pro 24 GiB
    with the 4 GiB cache, so it replaces that default. A user's RL_ROUTE_CACHE_BIAS keeps it off."""
    import os
    lookup = mtp is None and not getattr(args, "no_lookup", False) and "RL_ROUTE_CACHE_BIAS" not in os.environ
    if lookup:
        print("[redlite] prompt lookup speculative decoding (same output as plain decoding; --no-lookup disables)")
    return lookup


def _full_residency(res, cache_mib) -> bool:
    """the expert cache holds every expert (res = planner.native_residency of the model)"""
    return res is not None and (str(cache_mib) == "full" or (str(cache_mib).isdigit() and int(cache_mib) >= res.cache_mib))


def _route_bias_env(model, cache_mib, args, lookup: bool = False) -> None:
    """dev51 (roadmap 2c): cache-aware routing by default with a bounded expert cache.

    lambda = 0.5 is +5 % decode on the M4 Pro 24 GiB with a 4 GiB cache, with no measured quality loss: perplexity
    17.586 -> 17.583 (dev46) and the same agreement with Qwen's own API on 235 prompts (dev51). It changes which
    experts are picked when scores are close, so the binaries stay exact by default and --exact-routing turns it off.
    With every expert resident there are no misses and the bias does nothing, so it is not set.
    """
    import os
    from .planner import native_residency
    if lookup or getattr(args, "exact_routing", False) or "RL_ROUTE_CACHE_BIAS" in os.environ:
        return   # dev72: prompt lookup needs exact routing and gains more
    res = native_residency(model)
    full = str(cache_mib) == "full" or (res is not None and str(cache_mib).isdigit() and int(cache_mib) >= res.cache_mib)
    if not full:
        os.environ["RL_ROUTE_CACHE_BIAS"] = ROUTE_CACHE_BIAS_DEFAULT
        print(f"[redlite] cache-aware expert routing (lambda {ROUTE_CACHE_BIAS_DEFAULT}, bounded cache); --exact-routing disables")


def _steer_args(args) -> list[str]:
    """dev52: redlite-generate steering options (and dev52b --history) from `redlite chat`"""
    out: list[str] = []
    for flag, value in (("--steer", args.steer), ("--steer-layers", args.steer_layers),
                        ("--steer-strength", args.steer_strength), ("--steer-tokens", args.steer_tokens),
                        ("--history", getattr(args, "history", None))):
        if value is not None:
            out += [flag, str(value)]
    return out


def cmd_chat(args) -> int:
    hw = detect(Path(args.model).parent if args.model else NATIVE_MODELS_DIR)
    _require_apple(hw)
    if args.model:
        model = Path(args.model).expanduser()
    else:
        # dev31: the best model present in models/ that this machine can hold (dev85: --coder, a coding model)
        pick = select_coder_model if getattr(args, "coder", False) else select_native_model
        picked = pick(NATIVE_MODELS_DIR, hw.ram_bytes, gpu_wired_limit_mib())
        if picked is None:
            _die(f"No native model found in {NATIVE_MODELS_DIR}. Download one: redlite download 24gb (and redlite download mtp)")
        model = picked
        print(f"[redlite] model {model.name} (best native model in {NATIVE_MODELS_DIR} for {hw.ram_bytes / GIB:.0f} GiB RAM)")
    if not model.is_file():
        _die(f"Model not found: {model}")
    _kv_env(args, hw, model, args.context)
    cache_mib = args.cache_mib
    if cache_mib is None:
        defaults = native_defaults(hw.ram_bytes, model, gpu_wired_limit_mib(), args.context)
        cache_mib = defaults.cache_mib
        print(f"[redlite] expert cache {cache_mib} MiB ({defaults.reason}); override with --cache-mib")
    _small_mac_note(hw)
    _gpu_limit_tip(hw, model, cache_mib)
    batch, mtp = _gpu_tuning(model, cache_mib, args, args.context)
    lookup = _lookup_for(model, cache_mib, mtp, args)
    _route_bias_env(model, cache_mib, args, lookup)
    try:
        return run_native_chat(
            str(model), args.context, cache_mib, args.max_tokens,
            args.temperature, args.top_k, args.top_p, args.seed,
            args.system, args.prompt, args.stats, args.no_stream, args.dry_run,
            batch=batch, json_stats=args.json, min_p=args.min_p,
            mtp=mtp, steer=_steer_args(args), mtp_max_context=native_mtp_max_context(hw.ram_bytes), lookup=lookup,
        )
    except FileNotFoundError:
        _die("Native Red Lite runtime not built. Run: make native")


# dev86: redlite serve --qwen4 --native. Context: the native KV cache is float32, about 51 MiB per 1K positions with the
# MTP block (docs/REDLITE_DEV86_QWEN4_PLAN.md, native server); the cache holds every expert of ISTA IQ3_S and the MTP
# block's at 18432 MiB, the value measured on the M4 Max 48 GiB. dev87 (docs/REDLITE_DEV87_CONTEXT.md): 131072 from 40 GiB
# of RAM, validated on that Mac; below, 65536 as before (never measured there).
QWEN4_NATIVE_CONTEXT = 131072
QWEN4_NATIVE_CONTEXT_SMALL = 65536
QWEN4_NATIVE_CACHE_MIB = 18432


def qwen4_native_context(ram_bytes: int) -> int:
    """The native Qwen4 server's default context on a Mac with this much memory (serve --qwen4 --native, delegate --native)."""
    return QWEN4_NATIVE_CONTEXT if ram_bytes / GIB >= 40 else QWEN4_NATIVE_CONTEXT_SMALL


def qwen4_native_gib(context: int, cache_mib: int, kv: str = "f32") -> float:
    """dev87: GiB the native Qwen4 server holds with its context full: the expert cache, 4.5 GiB for the dense weights and
    the working buffers (chunks of 2048), 3.34 GiB per 65536 positions. Fitted on the M4 Max 48 GiB at 65536 and 131072.
    With --kv f16 the K and V of ten attention layers and of the MTP block are half: 1.375 GiB less per 65536
    (measured footprint at 131072 to 262144 on the same Mac stays about 3 GiB under this, as in float32)."""
    return cache_mib / 1024 + 4.5 + (3.34 - (1.375 if kv == "f16" else 0.0)) * context / 65536


def qwen4_model_arg(name: str) -> Path:
    """dev86: the model argument of `redlite serve --qwen4` (and `redlite delegate --build`): a path, or a name
    (ista-iq3s, swift-q4, qwen4-swift-q4, a build's folder) resolved in the models folder; exits on an unknown name."""
    model = Path(name).expanduser()
    if not model.is_file():
        try:
            model = resolve_qwen4_model(NATIVE_MODELS_DIR, name)
        except ValueError as e:
            _die(str(e))
    return model.absolute()   # dev88: it goes into a login service's command line, and launchd starts in /


def _serve_qwen4(args) -> int:
    """dev86: Qwen4-35B-A3B through the llama.cpp of scripts/bootstrap_qwen4.sh, or with --native through
    redlite-qwen4-server (the native runtime, no third-party engine)."""
    from . import service
    cmd = _qwen4_cmd(args)
    # dev88: both engines hold their port while they load, so a second server is refused before it reads the model
    if not args.dry_run and (busy := service.port_busy(*service.address(cmd))):
        _die(busy)
    return run_qwen4_server(cmd, args.dry_run)


def _qwen4_cmd(args) -> list[str]:
    """dev88: the engine's command line for `serve --qwen4`, with every check and note; `redlite service` writes it
    into a LaunchAgent instead of running it."""
    if args.state_dir and not getattr(args, "native", False):   # also in cmd_serve, which a service does not go through
        _die("--state-dir is an option of the native Qwen4 server: redlite serve --qwen4 --native --state-dir DIR")
    model = qwen4_model_arg(args.model) if args.model else None
    hw = detect(model.parent if model else NATIVE_MODELS_DIR)
    _require_apple(hw)
    native = getattr(args, "native", False)
    model = model or (select_qwen4_native_model if native else select_qwen4_model)(NATIVE_MODELS_DIR, hw.ram_bytes)
    if model is None and native:
        _die(f"No Qwen4 model found in {NATIVE_MODELS_DIR / QWEN4_DIR}. Download one: redlite download qwen4-ista-iq3s, "
             "and redlite download qwen4-table")
    if model is None or not model.is_file():
        present = qwen4_models(NATIVE_MODELS_DIR)
        if present:   # the default is an Unsloth build; an ISTA-DASLab or Swift one is served only by name
            _die(f"No default Qwen4 build for this Mac in {NATIVE_MODELS_DIR / QWEN4_DIR}; name one of those present "
                 "(redlite serve --qwen4 NAME, redlite delegate --build NAME):\n  " +
                 "\n  ".join(sorted({f.relative_to(NATIVE_MODELS_DIR / QWEN4_DIR).parts[0] for f in present})))
        _die(f"No Qwen4 model found in {NATIVE_MODELS_DIR / QWEN4_DIR}. Download one: redlite download qwen4 "
             "(48 GiB) or qwen4-24gb, and redlite download qwen4-mtp")
    if args.kv and not getattr(args, "native", False):
        _die("--kv with --qwen4 is an option of the native server: add --native")
    context = args.context or qwen4_context(model)
    ple = qwen4_table(model, NATIVE_MODELS_DIR)
    if ple is None and "-00001-of-00002" in model.name and not model.with_name(model.name.replace("-00001-of-00002", "-00002-of-00002")).is_file():
        _die(f"{model.name} has no second part (the n-gram table) next to it, and no other Qwen4 build in "
             f"{NATIVE_MODELS_DIR / QWEN4_DIR} has one to lend. Download one: redlite download qwen4-table")
    key = _api_key_file(args)
    _check_key_files(args.extra)
    state_dir = None
    if args.state_dir:   # dev87: checked here so a wrong path fails before a model loads
        state_dir = str(Path(args.state_dir).expanduser().resolve())
        if not Path(state_dir).is_dir():
            _die(f"--state-dir {args.state_dir}: not a directory")
    if getattr(args, "native", False):
        if args.idle_unload and not state_dir and "--state-dir" not in args.extra:
            print("[redlite] note: without --state-dir the conversation is lost at each unload and the next turn reads "
                  "its whole prompt")
        big = hw.ram_bytes / GIB >= 40
        context = args.context or qwen4_native_context(hw.ram_bytes)
        cache = args.cache_mib or (QWEN4_NATIVE_CACHE_MIB if big else 4096)
        mtp_on = big and not args.no_mtp
        kv = args.kv or ("f16" if os.environ.get("RL_QWEN4_KV_F16") == "1" else "f32")   # the server inherits the variable
        print(f"[redlite] native Qwen4 server: model {model.name}, context {context}, expert cache {cache} MiB, MTP "
              f"{'on (two drafts, first-draft gate 0.7)' if mtp_on else 'off'}, K/V {kv}, thinking on (the client sets reasoning_effort: off, low, high, xhigh)")
        need = qwen4_native_gib(context, cache, kv)
        if big and need > NATIVE_WORKING_SET_FRACTION * hw.ram_bytes / GIB:
            print(f"[redlite] warning: a full context of {context} takes about {need:.0f} GiB, over "
                  f"{NATIVE_WORKING_SET_FRACTION:.0%} of this Mac's memory: the GPU may run out (lower --context"
                  f"{', or --kv f16' if kv == 'f32' else ''}"
                  f"{', or --no-mtp with --cache-mib 17408' if mtp_on else ''})")
        host = _open_host(args.host, key, args.extra)
        if host:
            _die(f"redlite-qwen4-server on {host} would answer anyone who reaches it: add --api-key-file FILE (the "
                 "key is the file's first line; clients send it as Authorization: Bearer KEY), or keep --host 127.0.0.1")
        try:
            return qwen4_native_server_cmd(str(model), args.host, args.port, context, str(ple) if ple else None,
                                           cache, mtp_on, args.batch, args.extra, key, state_dir, args.kv,
                                           args.idle_unload)
        except FileNotFoundError:
            _die("redlite-qwen4-server not found in .deps/redmetal or on PATH. In a checkout: make native (or bash "
                 "scripts/build_qwen4_server.sh)")
    mtp = NATIVE_MODELS_DIR / QWEN4_DIR / QWEN4_MTP_FILE
    mtp = str(mtp) if mtp.is_file() and not args.no_mtp else None
    if mtp and "UD-Q6_K_XL" in model.name and context > 131072 and hw.ram_bytes / GIB < 60:
        # M4 Max 48 GiB: with the MTP head this file ran out of GPU memory at 262K; without it a 251K prompt ran
        mtp = None
        print("[redlite] MTP off: UD-Q6_K_XL with MTP does not fit above a 131072 context on this Mac")
    print(f"[redlite] model {model.name}, context {context}, MTP {'on' if mtp else 'off'}, thinking on (the client "
          "sets reasoning_effort: off, low, high, xhigh)")
    if hw.ram_bytes / GIB < 40:
        print("[redlite] note: Qwen4 is measured on a 48 GiB Mac only; on this Mac start with a short context")
    _warn_open_host(_open_host(args.host, key, args.extra, ("--api-key-file", "--api-key")))
    try:
        return qwen4_server_cmd(str(model), args.host, args.port, context, mtp,
                                [*args.extra, *(["--api-key-file", key] if key else [])],
                                str(ple) if ple else None, args.idle_unload)
    except FileNotFoundError:
        env = os.environ.get(QWEN4_LLAMA_ENV)
        _die(f"{QWEN4_LLAMA_ENV}={env} is not an executable" if env else
             "llama.cpp for Qwen4 not found. In a checkout: scripts/bootstrap_qwen4.sh. Otherwise set "
             f"{QWEN4_LLAMA_ENV} to a llama-server built at the commit that script pins, or serve with --native")


CLAUDE_SKILL = ROOT / "integrations" / "claude-code" / "redlite-worker" / "SKILL.md"


def cmd_setup_claude_code(args) -> int:
    """dev86: installs the redlite-worker skill for Claude Code (the planner and reviewer of `redlite delegate`)."""
    if not CLAUDE_SKILL.is_file():
        _die(f"skill source not found: {CLAUDE_SKILL}")
    base = Path(args.project).expanduser() / ".claude" if args.project else Path.home() / ".claude"
    target = base / "skills" / "redlite-worker" / "SKILL.md"
    if args.dry_run:
        print(f"[redlite] would write {target}")
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(CLAUDE_SKILL.read_text())
    print(f"[redlite] wrote {target}")
    print("in Claude Code: ask to use the local worker for a task, or type /redlite-worker")
    if not shutil.which("pi"):
        print("the worker needs the pi coding agent: npm install -g @earendil-works/pi-coding-agent")
    return 0


def cmd_service(args) -> int:
    """dev88: redlite serve --qwen4 as a login service (redlite/service.py)."""
    from . import service
    if args.action == "uninstall":
        return service.uninstall(args.dry_run)
    if args.action == "restart":
        return service.restart(args.dry_run)
    if args.action == "status":
        return service.status()
    if args.action == "logs":
        return service.logs(args.lines, args.follow)
    rest = args.serve_args[1:] if args.serve_args[:1] == ["--"] else args.serve_args   # argparse keeps it or not
    # before argparse, which reads --api-key as short for --api-key-file and would print the key as a missing path
    for arg in rest:
        if _is_api_key_flag(arg):
            _die("redlite service: --api-key would write the key into the plist, readable by every user: put the key in "
                 "a file and use --api-key-file FILE")
        flag = arg.split("=")[0].replace("_", "-")   # the value is never echoed
        if flag in ("--hf-token", "-hft") or (flag.startswith("--api") and flag != "--api-key-file"):
            _die(f"redlite service: {flag} would write a secret into the plist, readable by every user: the service "
                 "takes no token, and a key only as --api-key-file FILE")
    serve = build_parser().parse_args(["serve", *rest])
    if not serve.qwen4:
        _die("redlite service runs redlite serve --qwen4: put its options after --, for example redlite service install "
             "-- --qwen4 ista-iq3s --api-key-file FILE")
    if serve.native:   # until dev88 B1: it loads the model, then takes its port
        _die("redlite service does not install --native yet: that server loads its model before it takes its port, so "
             "under launchd a taken port or a bad --state-dir would reload the model every minute (waits for dev88 B1).\n"
             "Until then: install without --native, or run redlite serve --qwen4 NAME --native by hand")
    if serve.dry_run:
        _die("--dry-run goes before --: redlite service install --dry-run -- --qwen4 NAME ...")
    for value in serve.extra:
        if not value.startswith(("-", "/")) and os.path.exists(value):
            _die(f"--engine-args {value}: launchd starts in /, give the full path")
    cmd = _qwen4_cmd(serve)
    _check_key_files(cmd)   # what goes into the plist, whatever put it there
    # both asked of the built command: the engine takes the last --host, also one inside --engine-args
    host = service.address(cmd)[0]
    if not service.key_configured(cmd):
        if not args.no_api_key:
            _die("redlite service install needs --api-key-file FILE after -- (or --no-api-key for a server only this "
                 "Mac reaches)")
        if not _loopback(host):
            _die("--no-api-key is accepted only with a loopback --host")
    return service.install(cmd, args.keep_awake, args.dry_run)


DELEGATE_EPILOG = """\
When nothing answers /health on the port, it starts
  redlite serve --qwen4 [BUILD] --port P --context N [--idle-unload S]
(llama.cpp; with --native: redlite serve --qwen4 [BUILD] ... --native
[--state-dir DIR]) detached, logs to ~/.cache/redlite/qwen4-server-P.log
and leaves it running after the task. A server on the port that serves another
model is refused; one that is still loading is waited for. A server started
with --api-key-file needs the same --api-key-file here. A login service (redlite service) loaded
for the port is waited for instead, and no second server is started.

exit codes:
  0    DELEGATE DONE: the run ended normally (review the diff: the model's summary is a claim)
  124  DELEGATE STOPPED: time limit reached
  125  DELEGATE STOPPED: the loop guard stopped the reasoning
  126  DELEGATE STOPPED: a tool call hung after its command was killed
  123  DELEGATE STOPPED: the model's answer was cut at the output limit before it finished
  1    DELEGATE FAILED: no run could start (pi missing, no server, another server on the port), or the server refused the request
  130, 143  interrupted (Ctrl-C, SIGTERM): pi and the commands it runs were stopped
  other  pi's own exit code (DELEGATE FAILED: pi exit N)
A stop leaves the files the model changed in place. Guide: docs/REDLITE_DEV86_SUBAGENT.md"""


def cmd_delegate(args) -> int:
    """dev86: one task for the local model (Qwen4 behind `redlite serve --qwen4`, driven by pi). See redlite/worker.py."""
    from . import service, worker
    task = " ".join(args.task).strip()
    if args.task_file:
        task = (sys.stdin.read() if args.task_file == "-" else Path(args.task_file).expanduser().read_text()).strip()
    if not task:
        _die("give the task as arguments, or --task-file FILE (- reads stdin)")
    served = service.serves(args.port)   # the login service is the server: options for one delegate starts do nothing
    progress = None if args.quiet else (lambda line: print(f"[redlite] {line}", file=sys.stderr, flush=True))
    kw = dict(port=args.port, context=args.context, thinking=None if args.thinking == "default" else args.thinking,
              timeout=args.timeout, session=args.session, start_server=not args.no_start,
              loop_guard=not args.no_loop_guard, context_files=not args.no_context_files, progress=progress,
              tool_timeout=args.tool_timeout, retries=args.retries, idle_unload=args.idle_unload,
              build=str(qwen4_model_arg(args.build)) if args.build and not (args.no_start or served) else None)
    cwd = Path(args.cwd).expanduser()
    if args.state_dir and not args.native:
        _die("--state-dir is an option of the native Qwen4 server: redlite delegate --native --state-dir DIR")
    if args.state_dir and not args.no_start:
        kw["state_dir"] = str(Path(args.state_dir).expanduser().resolve())
        if not Path(kw["state_dir"]).is_dir():
            _die(f"--state-dir {args.state_dir}: not a directory")
    if kw["context"] is None:
        kw["context"] = qwen4_native_context(detect(ROOT).ram_bytes) if args.native else 131072
    kw.update(native=args.native, api_key_file=_api_key_file(args))
    if served:
        given = [flag for flag, value in (("--build", args.build), ("--context", args.context), ("--native", args.native),
                                          ("--state-dir", args.state_dir), ("--idle-unload", args.idle_unload)) if value]
        kw["context"] = service.installed_context() or kw["context"]
        if given:   # from the command line or its REDLITE_DELEGATE_ variable
            print(f"[redlite] note: the login service serves port {args.port} and overrides {', '.join(given)} "
                  f"(context {kw['context']}; redlite service install changes its server)", file=sys.stderr)

    def terminated(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # a second one must not cut the clean-up short
        sys.exit(143)

    previous = signal.signal(signal.SIGTERM, terminated)   # dev88: as Ctrl-C does, it stops pi and a server still loading
    try:
        report = (worker.delegate_reviewed(task, cwd, rounds=args.review, **kw) if args.review
                  else worker.delegate(task, cwd, **kw))
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(json.dumps(report, indent=2) if args.json else worker.format_report(report))
    return 0 if report.get("ok") else int(report.get("exit") or 1)


def cmd_serve(args) -> int:
    if args.idle_unload and not args.qwen4:   # dev88: it used to be ignored without a word
        _die("--idle-unload needs --qwen4: the Qwen3 servers keep their model loaded")
    if args.state_dir and not (getattr(args, "qwen4", False) and args.native):
        _die("--state-dir is an option of the native Qwen4 server: redlite serve --qwen4 --native --state-dir DIR")
    if getattr(args, "qwen4", False):
        return _serve_qwen4(args)
    if args.native:
        return _serve_native(args)
    if not args.model:
        _die("redlite serve needs a model path (redlite serve --native picks one from the models folder)")
    key = _api_key_file(args)
    _check_key_files(args.extra)
    _, plan = _make_plan(args)
    _print_plan(plan)
    if not plan.safe and not args.force:
        _die("Plan rejected by safety budget. Use --force only if you accept macOS memory pressure/OOM risk.", 3)
    if key and plan.mode != "metal-resident":
        _die("--api-key-file: the ssd-cpu engine (oversized-moe) has no API key option")
    if plan.status == "CRITICAL" and not args.quiet_warning:
        print("[redlite] warning: CRITICAL resident margin; server concurrency should remain 1 on 24 GiB.")
    return run_server(args.model, plan, args.host, args.port, [*args.extra, *(["--api-key-file", key] if key else [])],
                      args.dry_run)


def _serve_native(args) -> int:
    if args.extra:   # run_native_server takes none: they used to be dropped without a word
        _die("--engine-args is not passed to redlite-server; its options are the ones redlite serve --native lists")
    key = _api_key_file(args)
    hw = detect(Path(args.model).parent if args.model else NATIVE_MODELS_DIR)
    _require_apple(hw)
    if args.model:
        model = Path(args.model).expanduser()
    else:   # dev60: as redlite chat, the best model present that this Mac can hold (dev85: --coder, a coding model)
        pick = select_coder_model if getattr(args, "coder", False) else select_native_model
        model = pick(NATIVE_MODELS_DIR, hw.ram_bytes, gpu_wired_limit_mib())
        if model is None:
            _die(f"No native model found in {NATIVE_MODELS_DIR}. Download one: redlite download 24gb (and redlite download mtp)")
        print(f"[redlite] model {model.name} (best native model in {NATIVE_MODELS_DIR} for {hw.ram_bytes / GIB:.0f} GiB RAM)")
    if not model.is_file():
        _die(f"Model not found: {model}")
    cache_mib = args.cache_mib
    context = args.context or 4096
    # dev56: a second slot holds another KV cache and DeltaNet state (72 MiB = 1536 positions at 48 KiB): the GPU
    # plan sizes for those positions too
    plan_context = native_plan_context(context, args.parallel)
    _kv_env(args, hw, model, plan_context)
    if cache_mib is None:
        defaults = native_defaults(hw.ram_bytes, model, gpu_wired_limit_mib(), plan_context)
        cache_mib = defaults.cache_mib
        print(f"[redlite] expert cache {cache_mib} MiB ({defaults.reason}); override with --cache-mib")
    _small_mac_note(hw)
    _gpu_limit_tip(hw, model, cache_mib)
    batch, mtp = _gpu_tuning(model, cache_mib, args, plan_context)
    lookup = _lookup_for(model, cache_mib, mtp, args)
    _route_bias_env(model, cache_mib, args, lookup)
    _warn_open_host(_open_host(args.host, key, []))
    try:
        return run_native_server(
            str(model), args.host, args.port, context, cache_mib,
            batch=batch, dry_run=args.dry_run, mtp=mtp, mtp_max_context=native_mtp_max_context(hw.ram_bytes),
            steer=_steer_args(args), parallel=args.parallel, lookup=lookup, api_key_file=key,
        )
    except FileNotFoundError:
        _die("Native Red Lite server not built. Run: make native")


def cmd_bench(args) -> int:
    _, plan = _make_plan(args)
    _print_plan(plan)
    if not plan.safe and not args.force:
        _die("Unsafe plan; benchmark not started.", 3)
    return run_bench(args.model, plan, args.prompt_tokens, args.gen_tokens, args.dry_run)


def _parse_contexts(value: str) -> list[int]:
    try:
        contexts = [int(v.strip()) for v in value.split(",") if v.strip()]
    except ValueError as e:
        raise argparse.ArgumentTypeError("contexts must be comma-separated integers") from e
    if not contexts or any(v <= 0 for v in contexts):
        raise argparse.ArgumentTypeError("contexts must contain positive integers")
    return contexts


def _idle_seconds(value: str) -> int:
    try:
        seconds = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected whole seconds, got {value!r}") from e
    if seconds < 1:
        raise argparse.ArgumentTypeError("must be at least 1 second")
    return seconds


def cmd_sweep(args) -> int:
    hw = detect(Path(args.model).parent)
    _require_apple(hw)
    return run_sweep(
        hw, args.model, args.contexts, args.prompt_tokens, args.gen_tokens,
        args.repetitions, args.output, args.max_swap_delta, args.min_free_percent,
        args.dry_run,
    )


def _add_plan_args(p, optional_model_help: str | None = None, context_help: str = "context positions (default: the plan's)"):
    p.add_argument("model", nargs="?" if optional_model_help else None, help=optional_model_help or "Path to a Qwen3-Next GGUF")
    p.add_argument("--mode", choices=["auto", "metal-resident", "ssd-cpu"], default="auto",
                   help="launcher execution mode (default auto: the plan's choice)")
    p.add_argument("-c", "--context", type=int, default=None, help=context_help)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="redlite", description="DwarfStar Red Lite: Qwen MoE models on Apple Silicon "
                                                         "(native runtime and launcher)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("doctor", help="Check Apple Silicon hardware, memory, dependencies, engines and the Qwen4 pieces")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("gpu-limit", help="Raise the GPU memory limit so every expert stays resident (Macs below 40 GiB, sudo)")
    s.add_argument("--boot", action="store_true", help="also set it at every boot (installs a LaunchDaemon)")
    s.add_argument("--off", action="store_true", help="restore the macOS default and remove the LaunchDaemon")
    s.add_argument("--mib", type=int, default=None, help="the limit in MiB (default: what full residency needs)")
    s.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    s.set_defaults(func=cmd_gpu_limit)
    s = sub.add_parser("pressure", help="Show current macOS memory pressure and swap")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_pressure)

    s = sub.add_parser("models", help="List the curated downloads (Qwen3-Next, Qwen3-Coder-Next, Qwen4, MTP heads)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("plan", help="Calculate RAM/SSD execution plan")
    _add_plan_args(s)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("bootstrap", help="Build the launcher's pinned llama.cpp and oversized-moe-runtime (Qwen4's "
                                         "llama.cpp: scripts/bootstrap_qwen4.sh)")
    s.add_argument("-j", "--jobs", type=int)
    s.set_defaults(func=cmd_bootstrap)

    s = sub.add_parser("setup-pi", help="Configure the pi coding agent for a local redlite serve --native (Qwen3) or --qwen4")
    s.add_argument("--port", type=int, default=8080, help="the server's port (default 8080)")
    s.add_argument("--host", default="127.0.0.1", help="the server's address (default 127.0.0.1; another Mac's name or "
                                                       "address when pi runs elsewhere)")
    s.add_argument("--base-url", default=None, metavar="URL",
                   help="the server's whole http(s) address ending in /v1, for one behind an HTTPS address; wins over "
                        "--host and --port")
    s.add_argument("--api-key-file", default=None, metavar="FILE",
                   help="the server's key file (redlite serve --api-key-file): pi reads its first line at request time "
                        "(\"apiKey\": \"!head -n 1 FILE\"), the key itself is not written to models.json")
    # dev65: 64K, the agent window that measured best (hard suite, CF2, M4 Max: 16/18 at 64K, 10/18 at 32K)
    s.add_argument("--context", type=int, default=None,
                   help="the --context the server runs with (default 65536; --qwen4: 262144)")
    s.add_argument("--qwen4", action="store_true",
                   help="write the provider redlite-qwen4 for redlite serve --qwen4 (with or without --native) instead")
    s.set_defaults(func=cmd_setup_pi)

    s = sub.add_parser("download", help="Download a curated GGUF from Hugging Face")
    s.add_argument("variant", nargs="?", default="24gb", help="a key or alias (redlite models; default 24gb)")
    s.add_argument("--dir", default=str(NATIVE_MODELS_DIR), help=f"Destination (default: {NATIVE_MODELS_DIR})")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(func=cmd_download)

    s = sub.add_parser("run", help="Run local completion/chat")
    _add_plan_args(s)
    s.add_argument("-p", "--prompt", default="Hello! Introduce yourself briefly.")
    s.add_argument("-n", "--tokens", type=int, default=512)
    s.add_argument("--single-turn", action="store_true", help="Exit after the first generated answer")
    s.add_argument("--quiet-warning", action="store_true")
    s.add_argument("--force", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--engine-args", dest="extra", nargs=argparse.REMAINDER, default=[], help="Remaining arguments are passed to the selected backend")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("chat", help="Chat with the persistent native Red Lite runtime")
    s.add_argument(
        "model", nargs="?", default=None,
        help=f"Path to the Qwen3-Next GGUF (default: the best one in {NATIVE_MODELS_DIR}: IQ3_XXS when RAM >= 40 GiB "
             "and its experts fit, else IQ2_XXS)",
    )
    s.add_argument("-p", "--prompt", help="Optional first user message")
    s.add_argument("--system", help="Optional system prompt")
    s.add_argument("-c", "--context", type=int, default=4096, help="Context positions (default: 4096)")
    s.add_argument(
        "--cache-mib", type=int, default=None,
        help="Routed-expert cache in MiB (default: every expert resident and preloaded when RAM >= 40 GiB and the "
             "model's expert payload fits, e.g. 17316 for IQ2_XXS / 28800 for IQ3_XXS; otherwise 4096)",
    )
    s.add_argument("--batch", type=int, default=None, help="Prompt tokens per batched prefill chunk (default: 2048; 1 = token by token)")
    s.add_argument("-n", "--max-tokens", type=int, default=256, help="Maximum tokens per answer (default: 256)")
    s.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7; 0 = greedy)")
    s.add_argument("--top-k", type=int, default=40, help="Top-k sampling candidates (default: 40; 0 = off)")
    s.add_argument("--top-p", type=float, default=0.95, help="Nucleus probability (default: 0.95)")
    s.add_argument("--min-p", type=float, default=None, help="Drop candidates below this fraction of the top probability (default: off; llama.cpp uses 0.05)")
    s.add_argument("--no-mtp", action="store_true", help="Do not use the MTP head for speculative decoding even when it applies")
    s.add_argument("--no-lookup", action="store_true",
                   help="No prompt lookup speculative decoding (on by default with every expert resident and no MTP)")
    s.add_argument("--exact-routing", action="store_true", help="Bounded cache: pick experts exactly as the model does (no cache-aware routing)")
    s.add_argument("--coder", action="store_true",
                   help="with no model path: the best Qwen3-Coder-Next file in the models folder for this Mac (CG2, then CF2)")
    s.add_argument("--kv", choices=("f32", "f16"), default=None,
                   help="KV cache precision: f32 (float) or f16 (half the context memory, faster at long contexts, outputs "
                        "can differ slightly). Default: f32, or f16 where it is what lets every expert stay resident")
    s.add_argument("--steer", default=None, help="Activation steering vector (scripts/dev/steer_extract.py); /steer S in the chat changes the strength")
    s.add_argument("--steer-layers", default=None, help="Steered layers A-B (default 16-31)")
    s.add_argument("--steer-strength", type=float, default=None, help="Steering strength (default 1; typical 0.2-0.5 over 8-12 layers)")
    s.add_argument("--steer-tokens", type=int, default=None, help="Steer only the first N tokens of each answer")
    s.add_argument("--history", default=None, help="Prefilled conversation: a text file of 'user: ...' / 'assistant: ...' turns read before the first message")
    s.add_argument("--seed", type=int, default=0, help="Sampling seed (default: fixed native seed)")
    s.add_argument("--stats", action="store_true", help="Print per-turn runtime statistics")
    s.add_argument("--json", action="store_true", help="Write per-turn statistics as JSON lines on stderr")
    s.add_argument("--no-stream", action="store_true", help="Print each answer only when complete")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(func=cmd_chat)

    s = sub.add_parser("serve", help="Start an OpenAI-compatible HTTP server (Qwen3-Next, Qwen3-Coder-Next or Qwen4; "
                                     "with --native also the Anthropic Messages API)")
    _add_plan_args(s, optional_model_help="Qwen3-Next GGUF path (--native: default, the best one in the models folder). With "
                                 "--qwen4: a path, a name (ista-iq3s, qwen4-swift-q4) or a build's folder (default: the "
                                 "best build for this Mac)",
                   context_help="context positions (default: the plan's; --native 4096; --qwen4 the build's, 262144 for "
                                "UD-Q4_K_XL; --qwen4 --native 131072, 65536 below 40 GiB of RAM)")
    s.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    s.add_argument("--port", type=int, default=8080, help="TCP port (default 8080)")
    s.add_argument("--api-key-file", default=None, metavar="FILE",
                   help="require \"Authorization: Bearer KEY\" on every request but GET /health, KEY the first line of "
                        "FILE (native servers and llama-server; needed for --qwen4 --native beyond 127.0.0.1)")
    s.add_argument("--native", action="store_true",
                   help="Serve with the native Red Lite runtime (redlite-server; with --qwen4, redlite-qwen4-server) "
                        "instead of llama.cpp")
    s.add_argument("--qwen4", action="store_true",
                   help="Serve Qwen4-35B-A3B (models folder qwen4/) through llama.cpp with thinking, MTP and a long context; "
                        "with --native through the native runtime (redlite-qwen4-server, no llama.cpp). --coder, "
                        "--steer*, --parallel, --no-lookup and --exact-routing are Qwen3 options and do not apply")
    s.add_argument("--state-dir", default=None, metavar="DIR",
                   help="--qwen4 --native: store checkpoints of the session state in DIR (about 50 KiB per token; at the first "
                        "user turn and at the end of a prompt) and restore the longest match for a new conversation or after "
                        "a restart; DIR must exist")
    s.add_argument("--idle-unload", type=_idle_seconds, default=None, metavar="SECONDS",
                   help="--qwen4: unload the model after SECONDS without a request; the next request loads it again "
                        "(llama-server --sleep-idle-seconds, or the native server's --idle-unload)")
    s.add_argument("--cache-mib", type=int, default=None,
                   help="--native: routed-expert cache in MiB (default: the model's full-residency cache when RAM >= 40 GiB "
                        "and it fits, otherwise 4096; --qwen4 --native: 18432 from 40 GiB, otherwise 4096)")
    s.add_argument("--batch", type=int, default=None,
                   help="--native: prompt tokens per batched prefill chunk (default: 2048)")
    s.add_argument("--no-mtp", action="store_true",
                   help="no MTP speculative decoding (--native, and --qwen4 with or without --native)")
    s.add_argument("--no-lookup", action="store_true",
                   help="--native: no prompt lookup speculative decoding (on by default with every expert resident and no MTP)")
    s.add_argument("--exact-routing", action="store_true", help="--native, bounded cache: no cache-aware expert routing")
    s.add_argument("--coder", action="store_true",
                   help="with no model path: the best Qwen3-Coder-Next file in the models folder for this Mac (CG2, then CF2)")
    s.add_argument("--kv", choices=("f32", "f16"), default=None,
                   help="--native: KV cache precision: f32 (float) or f16 (half the context memory, outputs can differ "
                        "slightly). Default: f32, or f16 where it is what lets every expert stay resident (--qwen4 "
                        "--native: f32)")
    s.add_argument("--steer", default=None, help="--native: activation steering vector for the generated tokens")
    s.add_argument("--steer-layers", default=None, help="--native: steered layers A-B (default 16-31)")
    s.add_argument("--steer-strength", type=float, default=None, help="--native: steering strength (default 1)")
    s.add_argument("--steer-tokens", type=int, default=None, help="--native: steer only the first N tokens of each answer")
    s.add_argument("--parallel", type=int, choices=(1, 2), default=1,
                   help="--native: requests served at the same time (2 needs every expert resident; their decode steps share "
                        "one pass over the weights)")
    s.add_argument("--quiet-warning", action="store_true", help="launcher: no warning on a CRITICAL memory margin")
    s.add_argument("--force", action="store_true", help="launcher: start even when the plan fails the memory budget")
    s.add_argument("--dry-run", action="store_true", help="print the server command line without starting it")
    s.add_argument("--engine-args", dest="extra", nargs=argparse.REMAINDER, default=[],
                   help="the remaining arguments go to the engine: llama-server (launcher, --qwen4) or "
                        "redlite-qwen4-server (--qwen4 --native: only its own options, redlite-qwen4-server --help); "
                        "not accepted with --native for Qwen3")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("service", help="Run redlite serve --qwen4 as a login service (launchd, macOS)")
    s.set_defaults(func=cmd_service)
    actions = s.add_subparsers(dest="action", required=True)
    a = actions.add_parser("install", help="write the LaunchAgent and start it: the server starts at every login",
                           usage="redlite service install [--keep-awake] [--no-api-key] [--dry-run] -- SERVE ARGS")
    a.add_argument("--keep-awake", action="store_true", help="no idle sleep while the server runs, on power (caffeinate -s)")
    a.add_argument("--no-api-key", action="store_true", help="install without --api-key-file (loopback --host only)")
    a.add_argument("--dry-run", action="store_true", help="print the plist and the launchctl commands, change nothing")
    a.add_argument("serve_args", nargs=argparse.REMAINDER, metavar="-- SERVE ARGS",
                   help="what one would type after redlite serve, --qwen4 included (--native not until dev88 B1)")
    for name, text in (("uninstall", "stop the server and remove the LaunchAgent"), ("restart", "start it again")):
        actions.add_parser(name, help=text).add_argument("--dry-run", action="store_true",
                                                         help="print the commands, change nothing")
    actions.add_parser("status", help="installed, loaded, and what /health answers")
    a = actions.add_parser("logs", help="the server's log", description="The server's log. It grows while the service "
                           "runs; redlite service restart (and install) renames it server.log.1 above 10 MiB.")
    a.add_argument("-n", dest="lines", type=int, default=50, help="lines from the end (default 50)")
    a.add_argument("-f", dest="follow", action="store_true", help="follow the log")

    s = sub.add_parser("setup-claude-code", help="Install the Claude Code skill that delegates code writing to redlite delegate")
    s.add_argument("--project", help="install into this project's .claude/ instead of ~/.claude/")
    s.add_argument("--dry-run", action="store_true", help="print where the skill would be written, write nothing")
    s.set_defaults(func=cmd_setup_claude_code)

    s = sub.add_parser("delegate", help="Hand one coding task to the local Qwen4 (sub-agent for a planner such as Claude Code)",
                       formatter_class=argparse.RawDescriptionHelpFormatter, epilog=DELEGATE_EPILOG)
    s.add_argument("task", nargs="*", help="the task, in plain words (or use --task-file)")
    s.add_argument("--task-file", help="read the task from this file (- for stdin)")
    s.add_argument("--cwd", default=".", help="the directory the model works in (default: here)")
    s.add_argument("--thinking", choices=["default", "off", "low", "high", "xhigh"], default="high",
                   help="reasoning effort (default high)")
    s.add_argument("--timeout", type=float, default=3600,
                   help="seconds before the run is stopped, retries included; with --review each conversation (task, "
                        "review, fix) has this limit of its own (default 3600)")
    s.add_argument("--tool-timeout", type=float, default=600, metavar="SECONDS",
                   help="kill a command the model started that is still running after this long, so the model can "
                        "go on (a server in the foreground, a prompt waiting on input); 0 never (default 600)")
    s.add_argument("--retries", type=int, default=1, metavar="N",
                   help="start the task again up to N times when the run was stopped by the loop guard, a hung "
                        "tool call or an answer cut at the output limit, within the same --timeout (default 1; 0 "
                        "reports the stop at once)")
    s.add_argument("--session", help="a name: the same name later continues this conversation (fixes after a review)")
    s.add_argument("--review", type=int, default=0, metavar="N",
                   help="after the task, a second conversation of the model reviews the result and its defects go back "
                        "for a fix, up to N times (no stronger model needed; default 0)")
    s.add_argument("--port", type=int, default=int(os.environ.get("REDLITE_PORT", "8080")),
                   help="the server's port (default 8080, or REDLITE_PORT)")
    s.add_argument("--context", type=int, default=None,
                   help="context of a server this command starts, and the window pi is told (default 131072; with "
                        "--native on a Mac under 40 GiB of RAM 65536; with a running server that has less, pass its value)")
    s.add_argument("--native", action="store_true", default=os.environ.get("REDLITE_DELEGATE_NATIVE") == "1",
                   help="a server this command starts is Red Lite's own (redlite serve --qwen4 --native), not llama.cpp "
                        "(default: REDLITE_DELEGATE_NATIVE=1)")
    s.add_argument("--state-dir", metavar="DIR",
                   help="with --native: the server this command starts keeps state checkpoints in DIR (redlite serve "
                        "--state-dir)")
    s.add_argument("--api-key-file", metavar="FILE",
                   help="the server's key file (redlite serve --api-key-file): read by pi "
                        "(delegate never opens it) and given to a server this command starts")
    s.add_argument("--build", default=os.environ.get("REDLITE_DELEGATE_BUILD") or None, metavar="NAME",
                   help="Qwen4 build of a server this command starts: a path or a name redlite serve --qwen4 takes "
                        "(default: REDLITE_DELEGATE_BUILD, else the default build for this Mac)")
    s.add_argument("--idle-unload", type=_idle_seconds, metavar="SECONDS",
                   default=os.environ.get("REDLITE_DELEGATE_IDLE_UNLOAD") or None,
                   help="a server this command starts unloads the model after SECONDS without a request "
                        "(default: REDLITE_DELEGATE_IDLE_UNLOAD, else never)")
    s.add_argument("--no-start", action="store_true", help="fail when no server answers instead of starting one")
    s.add_argument("--no-loop-guard", action="store_true", help="do not stop a run whose reasoning repeats itself")
    s.add_argument("--no-context-files", action="store_true", help="do not load AGENTS.md / CLAUDE.md of the directory")
    s.add_argument("--json", action="store_true", help="print the report as JSON")
    s.add_argument("--quiet", action="store_true", help="no progress lines on stderr")
    s.set_defaults(func=cmd_delegate)

    s = sub.add_parser("bench", help="Benchmark selected execution profile")
    _add_plan_args(s)
    s.add_argument("--prompt-tokens", type=int, default=256)
    s.add_argument("--gen-tokens", type=int, default=128)
    s.add_argument("--force", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("sweep", help="Benchmark multiple resident context depths with swap telemetry")
    s.add_argument("model", help="Path to a Qwen3-Next GGUF")
    s.add_argument("--contexts", type=_parse_contexts, default=[2048, 4096, 8192], help="comma-separated depths; default 2048,4096,8192")
    s.add_argument("--prompt-tokens", type=int, default=256)
    s.add_argument("--gen-tokens", type=int, default=128)
    s.add_argument("-r", "--repetitions", type=int, default=2)
    s.add_argument("--max-swap-delta", type=float, default=0.5, help="stop after a depth grows swap by more than this many GiB")
    s.add_argument("--min-free-percent", type=int, default=10, help="stop if macOS system-wide free memory falls below this percentage")
    s.add_argument("--output", default="benchmarks/redlite-sweep.json")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(func=cmd_sweep)

    return p


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    # before argparse, which would print the key: as a missing --api-key-file, or among the unrecognized arguments
    for arg in argv:
        if arg in ("--", "--engine-args"):   # what follows goes to the engine (service install checks it itself)
            break
        if _is_api_key_flag(arg):
            _die("redlite has no --api-key option; put the key in a file and pass --api-key-file FILE")
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\n[redlite] interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
