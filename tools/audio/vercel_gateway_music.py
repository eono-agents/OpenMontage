"""Music generation through the Vercel AI Gateway (ElevenLabs Music).

On the gateway, ElevenLabs Music is a speech model: the prompt is the text,
and length and vocals are ElevenLabs provider options (``musicLengthMs``,
``forceInstrumental``). Billed per second of generated audio.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from tools._vercel_gateway import client as gw
from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)
from tools.provider_pricing import PriceQuoteRequired

DEFAULT_MODEL = "elevenlabs/music-v2.5"
MIN_SECONDS = 3
MAX_SECONDS = 600


class VercelGatewayMusic(BaseTool):
    name = "vercel_gateway_music"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "music_generation"
    provider = "vercel_ai_gateway"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = ["env:AI_GATEWAY_API_KEY", "cmd:node"]
    install_instructions = gw.INSTALL_INSTRUCTIONS
    agent_skills = ["vercel-ai-gateway", "music", "elevenlabs"]
    fallback_tools = ["fal_elevenlabs_music", "music_gen", "google_music"]

    capabilities = ["generate_background_music", "generate_instrumental"]
    supports = {
        "instrumental": True,
        "style_control": True,
        "exact_duration": True,
        "live_catalog_pricing": True,
    }
    best_for = [
        "precisely timed background music through the same key as video, image and voice",
        "instrumental beds for short-form and tutorial videos",
    ]
    not_good_for = ["offline generation", "free music sourcing", "sub-3-second sound effects"]

    input_schema = {
        "type": "object",
        "required": ["prompt", "duration_seconds"],
        "properties": {
            "prompt": {"type": "string", "description": "Mood, style, instruments, tempo."},
            "duration_seconds": {"type": "number", "minimum": MIN_SECONDS, "maximum": MAX_SECONDS},
            "force_instrumental": {"type": "boolean", "default": True},
            "model": {"type": "string", "default": DEFAULT_MODEL, "description": "Gateway music model id."},
            "provider_options": {"type": "object", "description": "Extra AI SDK providerOptions (merged under elevenlabs)."},
            "output_path": {"type": "string", "default": "vercel_gateway_music.mp3"},
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=50, network_required=True)
    retry_policy = RetryPolicy(max_retries=0, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = ["prompt", "duration_seconds", "force_instrumental", "model", "provider_options"]
    side_effects = ["paid remote music generation via the Vercel AI Gateway", "writes audio file to output_path"]
    user_visible_verification = ["Listen to the track for mood, mix and duration"]

    def get_status(self) -> ToolStatus:
        return ToolStatus.AVAILABLE if gw.is_available() else ToolStatus.UNAVAILABLE

    def build_request(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """The JSON request for ``gateway.mjs music``. Raises ValueError on a bad request."""
        if not inputs.get("prompt"):
            raise ValueError("prompt is required")
        if inputs.get("duration_seconds") is None:
            raise ValueError("duration_seconds is required")
        duration = float(inputs["duration_seconds"])
        if not MIN_SECONDS <= duration <= MAX_SECONDS:
            raise ValueError(f"duration_seconds must be between {MIN_SECONDS} and {MAX_SECONDS}")
        request: dict[str, Any] = {
            "model": inputs.get("model") or DEFAULT_MODEL,
            "prompt": inputs["prompt"],
            "duration_seconds": duration,
            "force_instrumental": bool(inputs.get("force_instrumental", True)),
            "output_path": str(Path(inputs.get("output_path") or "vercel_gateway_music.mp3").resolve()),
        }
        if inputs.get("provider_options"):
            request["provider_options"] = inputs["provider_options"]
        return request

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        if inputs.get("duration_seconds") is None:
            raise ValueError("duration_seconds is required for cost estimation")
        entry = gw.model_entry(inputs.get("model") or DEFAULT_MODEL)
        return round(gw.audio_seconds_cost(entry, float(inputs["duration_seconds"])), 4)

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        problem = gw.setup_problem()
        if problem:
            return ToolResult(success=False, error=problem)

        start = time.time()
        try:
            request = self.build_request(inputs)
        except ValueError as exc:
            return ToolResult(success=False, data={"provider": self.provider}, error=f"Invalid request: {exc}")
        try:
            estimate: Optional[float] = self.estimate_cost(inputs)
        except PriceQuoteRequired:
            estimate = None

        try:
            reply = gw.run_cli("music", request, timeout=900)
        except (gw.GatewayError, gw.GatewaySetupError) as exc:
            data: dict[str, Any] = {"provider": self.provider, "model": request["model"]}
            if isinstance(exc, gw.GatewayError):
                data["gateway_error"] = exc.error
            return ToolResult(
                success=False,
                data=data,
                error=f"Vercel AI Gateway music generation failed: {exc}",
                duration_seconds=round(time.time() - start, 2),
            )

        outputs = [o["path"] for o in reply.get("outputs", [])]
        output = outputs[0] if outputs else None
        actual = gw.reported_cost(reply)
        return ToolResult(
            success=True,
            data={
                "provider": self.provider,
                "model": request["model"],
                "prompt": request["prompt"],
                "duration_seconds": request["duration_seconds"],
                "force_instrumental": request["force_instrumental"],
                "output": output,
                "format": reply.get("format") or (Path(output).suffix.lstrip(".") if output else None),
                "warnings": reply.get("warnings", []),
                "generation_ids": gw.generation_ids(reply),
                "estimated_cost_usd": estimate,
                "cost_status": "gateway_reported" if actual is not None else ("estimated" if estimate is not None else "unquoted"),
            },
            artifacts=outputs,
            cost_usd=actual if actual is not None else estimate,
            duration_seconds=round(time.time() - start, 2),
            model=request["model"],
        )
