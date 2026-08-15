#!/usr/bin/env python3
"""Obvius Lab Scene Orchestrator.

Two mutually-exclusive, verified scenes:
  personal  GPU0 LLM + GPU1 ASR/TTS + voice-stack.target active
  technical GPU0+GPU1 LLM + voice-stack.target inactive

The switch is ordered and transactional:
  stop voice -> set llama GPU visibility -> switch llama preset -> verify GPU
  ownership -> optionally start voice -> verify. One rollback is attempted on
  failure; there is intentionally no retry loop.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
SCENES_DIR = ROOT / "scenes"
LOG_FILE = ROOT / "orchestrator.log"
LLAMA_MONITOR = "http://127.0.0.1:7778"
VOICE_ROOT = Path.home() / "qwen-voice-agent"
VOICE_UNITS = (
    "livekit-server.service",
    "qwen-asr.service",
    "qwen-tts.service",
    "qwen-voice-agent.service",
    "voice-web.service",
    "voice-local-tls.service",
)


class OrchestrationError(RuntimeError):
    """A switch cannot safely continue."""


def log(message: str, level: str = "INFO") -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{level}] {message}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def systemctl(action: str, unit: str, timeout: int = 90) -> bool:
    try:
        result = subprocess.run(
            ["systemctl", "--user", action, unit],
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        log(f"systemctl {action} {unit}: timeout after {timeout}s", "ERROR")
        return False
    if result.returncode == 0:
        return True
    detail = (result.stderr or result.stdout).strip().replace("\n", " | ")
    log(f"systemctl {action} {unit}: {detail or 'failed'}", "ERROR")
    return False


def unit_state(unit: str) -> str:
    try:
        return subprocess.run(
            ["systemctl", "--user", "is-active", unit],
            text=True,
            capture_output=True,
            timeout=8,
        ).stdout.strip() or "unknown"
    except subprocess.TimeoutExpired:
        return "timeout"


def is_active(unit: str) -> bool:
    return unit_state(unit) == "active"


def api_json(path: str, method: str = "GET", payload: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    request = Request(f"{LLAMA_MONITOR}{path}", data=data, method=method, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except (URLError, OSError, json.JSONDecodeError) as exc:
        raise OrchestrationError(f"llama-monitor {method} {path}: {exc}") from exc


def http_healthy(url: str, timeout: int = 5) -> bool:
    try:
        with urlopen(Request(url, method="GET"), timeout=timeout) as response:
            return 200 <= response.status < 300
    except (URLError, OSError):
        return False


def wait_for(predicate, timeout: int, label: str, interval: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    log(f"timeout waiting for {label} after {timeout}s", "ERROR")
    return False


def load_scene(name: str) -> dict[str, Any]:
    path = SCENES_DIR / f"{name}.toml"
    if not path.is_file():
        raise OrchestrationError(f"unknown scene: {name}")
    with path.open("rb") as fh:
        scene = tomllib.load(fh)
    for section in ("meta", "voice", "llama"):
        if section not in scene:
            raise OrchestrationError(f"{path.name}: missing [{section}]")
    return scene


def monitor_settings() -> dict[str, Any]:
    data = api_json("/api/settings")
    if not isinstance(data, dict):
        raise OrchestrationError("invalid /api/settings response")
    return data


def monitor_gpu_env() -> dict[str, Any]:
    data = api_json("/api/gpu-env")
    env = data.get("env") if isinstance(data, dict) else None
    if not isinstance(env, dict):
        raise OrchestrationError("invalid /api/gpu-env response")
    return env


def monitor_presets() -> list[dict[str, Any]]:
    data = api_json("/api/presets")
    if not isinstance(data, list):
        raise OrchestrationError("invalid /api/presets response")
    return data


def preset_for(preset_id: str) -> dict[str, Any]:
    preset = next((item for item in monitor_presets() if item.get("id") == preset_id), None)
    if not isinstance(preset, dict):
        raise OrchestrationError(f"preset {preset_id!r} does not exist in llama-monitor")
    path = Path(str(preset.get("model_path", "")))
    if not path.is_file():
        raise OrchestrationError(f"preset {preset_id!r} model is missing: {path}")
    return preset


def update_gpu_devices(expected: str, dry_run: bool = False) -> bool:
    current = monitor_gpu_env()
    observed = str(current.get("devices", ""))
    if observed == expected:
        log(f"llama CUDA visibility already {expected}")
        return True
    if dry_run:
        log(f"DRY-RUN: would change llama CUDA visibility {observed!r} -> {expected!r}")
        return True
    updated = {**current, "devices": expected}
    result = api_json("/api/gpu-env", method="PUT", payload=updated)
    if not isinstance(result, dict) or not result.get("ok"):
        raise OrchestrationError(f"failed to update GPU visibility: {result}")
    verified = str(monitor_gpu_env().get("devices", ""))
    if verified != expected:
        raise OrchestrationError(f"GPU visibility mismatch after update: expected {expected!r}, got {verified!r}")
    log(f"llama CUDA visibility set to {expected}")
    return True


def gpu_processes() -> dict[str, set[int]]:
    """Return command line -> physical GPU indices for every compute process."""
    gpu_lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True, timeout=10
    ).splitlines()
    index_by_uuid: dict[str, int] = {}
    for line in gpu_lines:
        index, uuid = line.split(",", 1)
        index_by_uuid[uuid.strip()] = int(index.strip())

    app_lines = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True, timeout=10
    ).splitlines()
    processes: dict[str, set[int]] = {}
    for line in app_lines:
        if "," not in line:
            continue
        uuid, pid = (value.strip() for value in line.split(",", 1))
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode().strip()
        except OSError:
            continue
        if command and uuid in index_by_uuid:
            processes.setdefault(command, set()).add(index_by_uuid[uuid])
    return processes


def llama_gpu_set() -> set[int]:
    return {gpu for command, gpus in gpu_processes().items() if "llama-server" in command for gpu in gpus}


def validate_preset_layout(scene: dict[str, Any]) -> list[str]:
    llama = scene["llama"]
    preset = preset_for(llama["preset_id"])
    errors: list[str] = []
    expected = {
        "split_mode": llama.get("expected_split_mode", ""),
        "tensor_split": llama.get("expected_tensor_split", ""),
    }
    for key, value in expected.items():
        if str(preset.get(key, "")) != str(value):
            errors.append(f"preset {key} expected {value!r}, got {preset.get(key)!r}")
    if "expected_main_gpu" in llama and preset.get("main_gpu") != llama["expected_main_gpu"]:
        errors.append(f"preset main_gpu expected {llama['expected_main_gpu']}, got {preset.get('main_gpu')}")
    return errors


def llama_matches(scene: dict[str, Any]) -> bool:
    llama = scene["llama"]
    try:
        settings = monitor_settings()
        devices = str(monitor_gpu_env().get("devices", ""))
        expected_gpus = set(llama["expected_gpus"])
        return (
            settings.get("preset_id") == llama["preset_id"]
            and devices == llama["visible_devices"]
            and http_healthy(llama["health_url"])
            and llama_gpu_set() == expected_gpus
        )
    except (OrchestrationError, subprocess.SubprocessError):
        return False


def switch_llama(scene: dict[str, Any], dry_run: bool = False) -> bool:
    llama = scene["llama"]
    layout_errors = validate_preset_layout(scene)
    if layout_errors:
        raise OrchestrationError("invalid target preset: " + "; ".join(layout_errors))
    if llama_matches(scene):
        log(f"llama preset '{llama['preset_name']}' and GPU topology already healthy")
        return True
    if dry_run:
        log(f"DRY-RUN: would start preset '{llama['preset_name']}' on GPU {llama['expected_gpus']}")
        return True

    settings = monitor_settings()
    preset = preset_for(llama["preset_id"])
    log(f"stopping llama-server before preset '{llama['preset_name']}'")
    result = api_json("/api/stop", method="POST")
    if isinstance(result, dict) and result.get("ok") is False:
        raise OrchestrationError(f"llama-monitor refused stop: {result}")
    if not wait_for(lambda: not http_healthy(llama["health_url"], timeout=2), 45, "llama-server shutdown"):
        raise OrchestrationError("previous llama-server did not release :8080")

    payload = {
        **preset,
        "port": settings.get("port", 8080),
        "llama_server_path": settings["llama_server_path"],
        "llama_server_cwd": settings["llama_server_cwd"],
        "models_dir": settings.get("models_dir", ""),
    }
    log(f"starting llama preset '{llama['preset_name']}'")
    result = api_json("/api/start", method="POST", payload=payload, timeout=60)
    if not isinstance(result, dict) or not result.get("ok"):
        raise OrchestrationError(f"llama-monitor start failed: {result}")
    if not wait_for(lambda: http_healthy(llama["health_url"], timeout=5), llama["health_timeout"], "llama-server health"):
        raise OrchestrationError("target llama-server did not become healthy")
    if not wait_for(lambda: llama_gpu_set() == set(llama["expected_gpus"]), 45, "LLM GPU topology"):
        raise OrchestrationError(f"LLM is on GPU {sorted(llama_gpu_set())}, expected {llama['expected_gpus']}")
    current = monitor_settings()
    result = api_json("/api/settings", method="PUT", payload={**current, "preset_id": llama["preset_id"]})
    if not isinstance(result, dict) or not result.get("ok"):
        raise OrchestrationError(f"failed to persist active preset: {result}")
    if monitor_settings().get("preset_id") != llama["preset_id"]:
        raise OrchestrationError("llama-monitor active preset ID differs from target")
    log(f"llama preset '{llama['preset_name']}' healthy on GPU {llama['expected_gpus']}")
    return True


def stop_voice_stack(dry_run: bool = False) -> bool:
    if dry_run:
        log("DRY-RUN: would stop voice-stack.target and all voice units")
        return True
    if not systemctl("stop", "voice-stack.target", timeout=90):
        return False
    # The timer may have been started manually while its target was inactive.
    # Stop it explicitly so the technical scene cannot retain a background watchdog.
    if is_active("voice-watchdog.timer") and not systemctl("stop", "voice-watchdog.timer", timeout=30):
        return False
    # Also clean any unit manually started outside the target.
    for unit in VOICE_UNITS:
        if is_active(unit) and not systemctl("stop", unit, timeout=60):
            return False
    if not wait_for(
        lambda: not is_active("voice-watchdog.timer") and all(not is_active(unit) for unit in VOICE_UNITS),
        90,
        "voice services and watchdog to stop",
    ):
        return False
    log("voice stack stopped")
    return True


def run_voice_preflight(timeout: int = 720) -> bool:
    script = VOICE_ROOT / "scripts" / "voice-preflight.py"
    python = VOICE_ROOT / ".venv-worker" / "bin" / "python"
    if not script.is_file() or not python.is_file():
        log("voice preflight script or worker venv is missing", "ERROR")
        return False
    deadline = time.monotonic() + timeout
    last_output = ""
    while time.monotonic() < deadline:
        result = subprocess.run([str(python), str(script)], text=True, capture_output=True, timeout=90)
        if result.returncode == 0:
            log("voice preflight passed")
            return True
        last_output = (result.stdout + result.stderr).strip().replace("\n", " | ")[-900:]
        time.sleep(5)
    log(f"voice preflight failed: {last_output}", "ERROR")
    return False


def start_voice_stack(scene: dict[str, Any], dry_run: bool = False) -> bool:
    voice = scene["voice"]
    if dry_run:
        log(f"DRY-RUN: would start {voice['target']} and {voice['watchdog_timer']}")
        return True
    if not systemctl("start", voice["target"], timeout=90):
        return False
    if not systemctl("start", voice["watchdog_timer"], timeout=30):
        return False
    if not wait_for(lambda: is_active(voice["target"]) and is_active(voice["watchdog_timer"]), 45, "voice target and watchdog"):
        return False
    return run_voice_preflight()


def scene_issues(scene: dict[str, Any], include_preflight: bool = False) -> list[str]:
    issues: list[str] = []
    llama = scene["llama"]
    voice = scene["voice"]
    try:
        settings = monitor_settings()
        devices = str(monitor_gpu_env().get("devices", ""))
        if settings.get("preset_id") != llama["preset_id"]:
            issues.append(f"preset={settings.get('preset_id')!r}, expected {llama['preset_id']!r}")
        if devices != llama["visible_devices"]:
            issues.append(f"CUDA devices={devices!r}, expected {llama['visible_devices']!r}")
        if not http_healthy(llama["health_url"]):
            issues.append("llama-server unhealthy")
        observed_gpus = llama_gpu_set()
        if observed_gpus != set(llama["expected_gpus"]):
            issues.append(f"LLM GPUs={sorted(observed_gpus)}, expected {llama['expected_gpus']}")
        issues.extend(validate_preset_layout(scene))
    except (OrchestrationError, subprocess.SubprocessError) as exc:
        issues.append(str(exc))

    if voice["expected"] == "active":
        if not is_active(voice["target"]):
            issues.append(f"{voice['target']} is {unit_state(voice['target'])}")
        if not is_active(voice["watchdog_timer"]):
            issues.append(f"{voice['watchdog_timer']} is {unit_state(voice['watchdog_timer'])}")
        if include_preflight and not run_voice_preflight(timeout=20):
            issues.append("voice preflight failed")
    else:
        if is_active(voice["target"]):
            issues.append(f"{voice['target']} must be inactive")
        if is_active(voice["watchdog_timer"]):
            issues.append(f"{voice['watchdog_timer']} must be inactive")
        active_units = [unit for unit in VOICE_UNITS if is_active(unit)]
        if active_units:
            issues.append("voice units active: " + ", ".join(active_units))
    return issues


@dataclass
class Snapshot:
    preset_id: str
    devices: str
    llama_was_healthy: bool
    voice_was_active: bool


def snapshot() -> Snapshot:
    settings = monitor_settings()
    return Snapshot(
        preset_id=str(settings.get("preset_id", "")),
        devices=str(monitor_gpu_env().get("devices", "")),
        llama_was_healthy=http_healthy("http://127.0.0.1:8080/health"),
        voice_was_active=is_active("voice-stack.target"),
    )


def restore(previous: Snapshot) -> None:
    """One best-effort rollback. Never recurse/retry."""
    log("attempting one rollback to the previous scene state", "WARN")
    try:
        stop_voice_stack()
        update_gpu_devices(previous.devices)
        if previous.llama_was_healthy and previous.preset_id:
            # The previous layout may differ from either declarative scene; restore
            # the exact prior preset and verify health once, without retry loops.
            settings = monitor_settings()
            preset = preset_for(previous.preset_id)
            api_json("/api/stop", method="POST")
            if not wait_for(lambda: not http_healthy("http://127.0.0.1:8080/health", timeout=2), 45, "rollback llama-server shutdown"):
                raise OrchestrationError("rollback could not release :8080")
            payload = {**preset, "port": settings.get("port", 8080), "llama_server_path": settings["llama_server_path"], "llama_server_cwd": settings["llama_server_cwd"], "models_dir": settings.get("models_dir", "")}
            result = api_json("/api/start", method="POST", payload=payload, timeout=60)
            if not isinstance(result, dict) or not result.get("ok"):
                raise OrchestrationError(f"rollback start refused: {result}")
            if not wait_for(lambda: http_healthy("http://127.0.0.1:8080/health", timeout=5), 240, "rollback LLM health"):
                raise OrchestrationError("rollback LLM health failed")
            current = monitor_settings()
            result = api_json("/api/settings", method="PUT", payload={**current, "preset_id": previous.preset_id})
            if not isinstance(result, dict) or not result.get("ok"):
                raise OrchestrationError(f"rollback could not persist preset: {result}")
        if previous.voice_was_active:
            personal = load_scene("personal")
            start_voice_stack(personal)
        log("rollback completed", "WARN")
    except Exception as exc:  # Last-resort diagnostic only; do not loop.
        log(f"rollback failed: {exc}", "ERROR")


def switch_scene(name: str, dry_run: bool = False, force: bool = False) -> bool:
    scene = load_scene(name)
    meta, llama, voice = scene["meta"], scene["llama"], scene["voice"]
    log("=" * 72)
    log(f"scene request: {meta['name']} ({meta['id']})")
    log("=" * 72)

    issues = scene_issues(scene, include_preflight=not dry_run)
    if not force and not issues:
        log("scene is already healthy; no restart or model reload performed")
        return True
    if issues:
        log("current state differs: " + " ; ".join(issues), "WARN")
    if dry_run:
        log(f"DRY-RUN plan: stop voice -> CUDA_VISIBLE_DEVICES={llama['visible_devices']} -> preset {llama['preset_name']} -> voice {voice['expected']}")
        return True

    previous = snapshot()
    try:
        if not is_active("llama-monitor.service"):
            log("starting llama-monitor.service")
            if not systemctl("start", "llama-monitor.service", timeout=60):
                raise OrchestrationError("cannot start llama-monitor")
        if not stop_voice_stack():
            raise OrchestrationError("could not stop voice stack safely")
        update_gpu_devices(llama["visible_devices"])
        switch_llama(scene)
        if voice["expected"] == "active":
            if not start_voice_stack(scene):
                raise OrchestrationError("voice stack failed its preflight")
        final_issues = scene_issues(scene, include_preflight=voice["expected"] == "active")
        if final_issues:
            raise OrchestrationError("final validation failed: " + "; ".join(final_issues))
        log(f"scene '{meta['name']}' activated successfully")
        return True
    except Exception as exc:
        log(f"scene '{meta['name']}' failed: {exc}", "ERROR")
        restore(previous)
        return False


def classify_scene() -> str:
    personal = load_scene("personal")
    technical = load_scene("technical")
    if not scene_issues(personal):
        return "personal"
    if not scene_issues(technical):
        return "technical"
    return "unknown/degraded"


def show_status() -> bool:
    current = classify_scene()
    log(f"current scene: {current}")
    for unit in ("llama-monitor.service", "voice-stack.target", "voice-watchdog.timer", *VOICE_UNITS):
        log(f"  {unit}: {unit_state(unit)}")
    try:
        settings = monitor_settings()
        env = monitor_gpu_env()
        log(f"  llama preset: {settings.get('preset_id', 'unknown')}")
        log(f"  llama CUDA_VISIBLE_DEVICES: {env.get('devices', 'unknown')}")
        log(f"  llama physical GPUs: {sorted(llama_gpu_set())}")
    except Exception as exc:
        log(f"  llama-monitor state unavailable: {exc}", "ERROR")
    try:
        output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"], text=True, timeout=10)
        for line in output.splitlines():
            log(f"  GPU: {line}")
    except Exception as exc:
        log(f"  nvidia-smi unavailable: {exc}", "ERROR")
    return current != "unknown/degraded"


def list_scenes() -> None:
    for path in sorted(SCENES_DIR.glob("*.toml")):
        scene = load_scene(path.stem)
        log(f"{scene['meta']['id']}: {scene['meta']['name']} — {scene['meta']['description']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("personal", "technical", "toggle", "status", "list"))
    parser.add_argument("--dry-run", action="store_true", help="show a switch plan without changing services")
    parser.add_argument("--force", action="store_true", help="reload target even if it already validates")
    args = parser.parse_args()

    try:
        if args.command == "list":
            list_scenes()
            return 0
        if args.command == "status":
            return 0 if show_status() else 2
        if args.command == "toggle":
            current = classify_scene()
            if current == "personal":
                return 0 if switch_scene("technical", args.dry_run, args.force) else 1
            if current == "technical":
                return 0 if switch_scene("personal", args.dry_run, args.force) else 1
            log("toggle refused: current scene is unknown/degraded; choose personal or technical explicitly", "ERROR")
            return 2
        return 0 if switch_scene(args.command, args.dry_run, args.force) else 1
    except OrchestrationError as exc:
        log(str(exc), "ERROR")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
