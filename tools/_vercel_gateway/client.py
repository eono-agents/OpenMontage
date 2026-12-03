"""Python side of the Vercel AI Gateway bridge.

The generation itself runs in ``gateway.mjs`` (a Node CLI on the AI SDK), which
reads ``AI_GATEWAY_API_KEY`` from the environment. This module:

- finds ``node`` and checks that ``npm ci`` has been run in this folder
  (nothing is installed at runtime);
- runs one CLI subcommand with a JSON request on stdin and parses its JSON reply;
- reads live prices from the public model catalogue
  (https://ai-gateway.vercel.sh/v1/models, no key needed), cached in memory for
  the life of the process, and turns them into per-call cost estimates.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Optional

from tools.provider_pricing import PriceQuoteRequired

PACKAGE_DIR = Path(__file__).resolve().parent
CLI_PATH = PACKAGE_DIR / "gateway.mjs"
SDK_MARKER = PACKAGE_DIR / "node_modules" / "ai" / "package.json"
CATALOG_URL = "https://ai-gateway.vercel.sh/v1/models"
API_KEY_ENV = "AI_GATEWAY_API_KEY"
MIN_NODE_MAJOR = 22

INSTALL_INSTRUCTIONS = (
    f"Set {API_KEY_ENV} to a Vercel AI Gateway key "
    "(https://vercel.com/docs/ai-gateway), install Node.js >= 22, and run "
    "`npm ci` once in tools/_vercel_gateway (or `make setup`)."
)

# Gemini audio output is billed in tokens: 25 tokens per second of audio.
GEMINI_AUDIO_TOKENS_PER_SECOND = 25
# Typical narration pace used to turn characters into seconds for token-priced speech.
SPEECH_CHARS_PER_SECOND = 15.0


class GatewayError(RuntimeError):
    """The CLI ran and reported a failure (gateway, provider, or request)."""

    def __init__(self, message: str, *, error: Optional[dict[str, Any]] = None, exit_code: int = 1):
        super().__init__(message)
        self.error = error or {}
        self.exit_code = exit_code

    @property
    def retryable(self) -> bool:
        return bool(self.error.get("retryable"))


class GatewaySetupError(RuntimeError):
    """Node, the SDK install, or the API key is missing."""


# ---------------------------------------------------------------------------
# Runtime discovery
# ---------------------------------------------------------------------------


def node_binary() -> Optional[str]:
    """Path of the node executable (OPENMONTAGE_NODE overrides PATH lookup)."""
    override = os.environ.get("OPENMONTAGE_NODE", "").strip()
    if override:
        return override if Path(override).is_file() else None
    return shutil.which("node")


def api_key_present() -> bool:
    return bool(os.environ.get(API_KEY_ENV, "").strip())


def sdk_installed() -> bool:
    return SDK_MARKER.is_file()


def setup_problem() -> Optional[str]:
    """Human-readable reason the bridge cannot run, or None when it can."""
    if not api_key_present():
        return f"{API_KEY_ENV} is not set. {INSTALL_INSTRUCTIONS}"
    if node_binary() is None:
        return f"Node.js was not found on PATH. {INSTALL_INSTRUCTIONS}"
    if not sdk_installed():
        return (
            f"The AI SDK is not installed. Run `npm ci` in {PACKAGE_DIR} "
            "(or `make setup`) once."
        )
    return None


def is_available() -> bool:
    return setup_problem() is None


# ---------------------------------------------------------------------------
# CLI invocation
# ---------------------------------------------------------------------------


def run_cli(command: str, request: dict[str, Any], *, timeout: float = 1200) -> dict[str, Any]:
    """Run one gateway.mjs subcommand and return its parsed JSON reply.

    Raises GatewaySetupError when the runtime is missing and GatewayError when
    the CLI reports a failure.
    """
    problem = setup_problem()
    if problem:
        raise GatewaySetupError(problem)
    node = node_binary()
    try:
        proc = subprocess.run(
            [node, str(CLI_PATH), command],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=str(PACKAGE_DIR),
            env=os.environ.copy(),
        )
    except subprocess.TimeoutExpired as exc:
        raise GatewayError(
            f"Vercel AI Gateway {command} timed out after {int(timeout)} s",
            error={"type": "TimeoutError", "retryable": True},
        ) from exc
    return parse_cli_output(proc.stdout, proc.stderr, proc.returncode)


def parse_cli_output(stdout: str, stderr: str, returncode: int) -> dict[str, Any]:
    """Turn the CLI's stdout/exit code into a reply dict or a GatewayError."""
    payload: Optional[dict[str, Any]] = None
    for line in reversed((stdout or "").strip().splitlines()):
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            payload = candidate
            break
    if payload is None:
        detail = (stderr or stdout or "").strip()[-800:]
        raise GatewayError(
            f"Vercel AI Gateway CLI returned no JSON (exit {returncode}): {detail}",
            exit_code=returncode or 1,
        )
    if returncode != 0 or not payload.get("ok"):
        error = payload.get("error") or {}
        message = error.get("message") or "unknown error"
        kind = error.get("type")
        status = error.get("status_code")
        prefix = f"{kind} " if kind else ""
        suffix = f" (HTTP {status})" if status else ""
        raise GatewayError(f"{prefix}{message}{suffix}", error=error, exit_code=returncode or 1)
    return payload


def reported_cost(reply: dict[str, Any]) -> Optional[float]:
    """Sum of the gateway-reported cost across all calls in a CLI reply."""
    metadata = reply.get("provider_metadata")
    entries = metadata if isinstance(metadata, list) else [metadata]
    total = 0.0
    found = False
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        gateway = entry.get("gateway")
        if isinstance(gateway, dict) and gateway.get("cost") is not None:
            try:
                total += float(gateway["cost"])
                found = True
            except (TypeError, ValueError):
                continue
    return round(total, 6) if found else None


def generation_ids(reply: dict[str, Any]) -> list[str]:
    metadata = reply.get("provider_metadata")
    entries = metadata if isinstance(metadata, list) else [metadata]
    ids = []
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("gateway"), dict):
            gen = entry["gateway"].get("generationId")
            if gen:
                ids.append(gen)
    return ids


# ---------------------------------------------------------------------------
# Public catalogue (live prices)
# ---------------------------------------------------------------------------

_catalog_lock = threading.Lock()
_catalog_cache: Optional[dict[str, dict[str, Any]]] = None


def _fetch_catalog() -> list[dict[str, Any]]:
    import requests

    response = requests.get(CATALOG_URL, headers={"User-Agent": "OpenMontage"}, timeout=20)
    response.raise_for_status()
    return list(response.json().get("data") or [])


def catalog() -> dict[str, dict[str, Any]]:
    """Model id -> catalogue entry. Fetched once per process."""
    global _catalog_cache
    with _catalog_lock:
        if _catalog_cache is None:
            _catalog_cache = {m["id"]: m for m in _fetch_catalog() if m.get("id")}
        return _catalog_cache


def reset_catalog_cache() -> None:
    global _catalog_cache
    with _catalog_lock:
        _catalog_cache = None


def model_entry(model_id: str) -> dict[str, Any]:
    """Catalogue entry for a model; PriceQuoteRequired when it cannot be read."""
    try:
        entries = catalog()
    except Exception as exc:  # network down, catalogue changed shape
        raise PriceQuoteRequired(f"Vercel AI Gateway catalogue unavailable: {exc}") from exc
    entry = entries.get(model_id)
    if entry is None:
        raise PriceQuoteRequired(f"{model_id} is not in the Vercel AI Gateway catalogue")
    return entry


def models_of_type(model_type: str) -> list[dict[str, Any]]:
    try:
        return [m for m in catalog().values() if m.get("type") == model_type]
    except Exception:
        return []


def image_output_models() -> list[dict[str, Any]]:
    """Language models that answer with images (used through generateText)."""
    try:
        return [
            m
            for m in catalog().values()
            if m.get("type") == "language"
            and "image" in ((m.get("modalities") or {}).get("output") or [])
        ]
    except Exception:
        return []


def _num(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _select_row(
    rows: list[dict[str, Any]],
    wanted: dict[str, Any],
    price_key: str,
    ignore: tuple[str, ...] = (),
) -> Optional[dict[str, Any]]:
    """Pick the pricing row matching ``wanted``.

    A row matches when every condition key it carries equals the wanted value
    (a key the request leaves unset matches any value). Among matches the most
    specific row wins; ties resolve to the highest price so an estimate never
    undershoots.
    """
    best: Optional[tuple[int, float, dict[str, Any]]] = None
    for row in rows:
        conditions = {k: v for k, v in row.items() if k != price_key and k not in ignore}
        score = 0
        ok = True
        for key, value in conditions.items():
            want = wanted.get(key)
            if want is None:
                continue
            if str(want).lower() != str(value).lower():
                ok = False
                break
            score += 1
        if not ok:
            continue
        price = _num(row.get(price_key)) or 0.0
        candidate = (score, price, row)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    return best[2] if best else None


def video_price_per_second(entry: dict[str, Any], *, resolution: Optional[str], mode: Optional[str], audio: Optional[bool]) -> float:
    pricing = entry.get("pricing") or {}
    rows = pricing.get("video_duration_pricing")
    if not rows:
        if pricing.get("video_token_pricing"):
            raise PriceQuoteRequired(
                f"{entry['id']} is billed per video token "
                f"({json.dumps(pricing['video_token_pricing'])[:300]}); no per-second price"
            )
        raise PriceQuoteRequired(f"{entry['id']} has no published price in the gateway catalogue")
    row = _select_row(
        rows,
        {"resolution": resolution, "mode": mode, "audio": audio},
        price_key="cost_per_second",
    )
    if row is None:
        raise PriceQuoteRequired(
            f"No catalogue price for {entry['id']} at resolution={resolution} mode={mode} audio={audio}"
        )
    return float(row["cost_per_second"])


def image_price(entry: dict[str, Any], *, size: Optional[str] = None, quality: Optional[str] = None) -> float:
    pricing = entry.get("pricing") or {}
    rows = pricing.get("image_dimension_quality_pricing") or []
    if size or quality:
        row = _select_row(
            [r for r in rows if "operation" not in r and "style" not in r],
            {"size": size, "quality": quality},
            price_key="cost",
            ignore=("max_pixels", "min_pixels"),
        )
        if row is not None and (row.get("size") or row.get("quality")):
            return float(row["cost"])
    if _num(pricing.get("image")) is not None:
        return float(pricing["image"])
    default = next((r for r in rows if str(r.get("size", "")).lower() == "default"), None)
    if default is not None:
        return float(default["cost"])
    raise PriceQuoteRequired(
        f"{entry['id']} is billed per token without a per-image price; obtain a quote"
    )


def speech_cost(entry: dict[str, Any], text: str) -> tuple[float, str]:
    """Estimated cost of speaking ``text`` and the basis of the estimate."""
    pricing = entry.get("pricing") or {}
    per_char = _num(pricing.get("speech_input_character_cost"))
    if per_char is not None:
        return round(per_char * len(text), 6), "per input character (catalogue)"
    per_token = _num(pricing.get("audio_output_token_cost"))
    if per_token is not None:
        seconds = max(len(text) / SPEECH_CHARS_PER_SECOND, 1.0)
        input_cost = (_num(pricing.get("input")) or 0.0) * (len(text) / 4.0)
        cost = per_token * GEMINI_AUDIO_TOKENS_PER_SECOND * seconds + input_cost
        return round(cost, 6), (
            f"audio output tokens (catalogue), assuming {SPEECH_CHARS_PER_SECOND:g} chars/s "
            f"and {GEMINI_AUDIO_TOKENS_PER_SECOND} tokens/s"
        )
    per_second = _num(pricing.get("speech_output_cost_per_second"))
    if per_second is not None:
        seconds = max(len(text) / SPEECH_CHARS_PER_SECOND, 1.0)
        return round(per_second * seconds, 6), "per output second (catalogue), estimated length"
    raise PriceQuoteRequired(f"{entry['id']} has no published speech price in the gateway catalogue")


def audio_seconds_cost(entry: dict[str, Any], seconds: float) -> float:
    per_second = _num((entry.get("pricing") or {}).get("speech_output_cost_per_second"))
    if per_second is None:
        raise PriceQuoteRequired(f"{entry['id']} has no per-second audio price in the gateway catalogue")
    return round(per_second * seconds, 6)
