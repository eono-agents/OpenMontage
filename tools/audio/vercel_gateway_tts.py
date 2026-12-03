"""Text-to-speech through the Vercel AI Gateway (AI SDK ``generateSpeech``).

One key reaches Gemini, ElevenLabs, OpenAI, fish.audio, Microsoft MAI, Mistral
and other speech models. Gemini TTS returns WAV and ignores ``speed``; style is
given in plain words through ``instructions``.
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

DEFAULT_MODEL = "google/gemini-3.8-flash-tts"
DEFAULT_GEMINI_VOICE = "Kore"


class VercelGatewayTTS(BaseTool):
    name = "vercel_gateway_tts"
    version = "0.1.0"
    tier = ToolTier.VOICE
    capability = "tts"
    provider = "vercel_ai_gateway"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = ["env:AI_GATEWAY_API_KEY", "cmd:node"]
    install_instructions = gw.INSTALL_INSTRUCTIONS
    agent_skills = ["vercel-ai-gateway"]
    fallback = "piper_tts"
    fallback_tools = ["piper_tts"]

    capabilities = ["text_to_speech", "voice_selection", "style_instructions", "list_models"]
    supports = {
        "voice_cloning": False,
        "multilingual": True,
        "offline": False,
        "style_control": True,
        "multi_speaker": False,
        "live_catalog_pricing": True,
    }
    best_for = [
        "narration through one key across Gemini, ElevenLabs, OpenAI and other speech models",
        "directed delivery with plain-language style instructions (Gemini TTS)",
    ]
    not_good_for = ["voice clone matching", "fully offline production", "word-level timestamps"]

    input_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["generate", "list_models"],
                "default": "generate",
                "description": "list_models returns the gateway's speech models and prices.",
            },
            "text": {"type": "string", "minLength": 1},
            "model": {
                "type": "string",
                "default": DEFAULT_MODEL,
                "description": "Gateway model id, e.g. google/gemini-3.8-flash-tts, elevenlabs/eleven-v3, openai/tts-1-hd.",
            },
            "voice": {
                "type": "string",
                "description": "Provider voice name or id. Gemini default: Kore.",
            },
            "voice_id": {"type": "string", "description": "tts_selector alias for voice."},
            "instructions": {
                "type": "string",
                "description": "Delivery/style direction, e.g. 'warm, unhurried, smiling'.",
            },
            "speed": {"type": "number", "description": "Speed multiplier (ignored by Gemini TTS)."},
            "language": {"type": "string", "description": "ISO 639-1 code or 'auto' (provider dependent)."},
            "output_format": {"type": "string", "description": "e.g. mp3 or wav (provider dependent)."},
            "provider_options": {"type": "object", "description": "Passed through as AI SDK providerOptions."},
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=50, network_required=True)
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = [
        "text",
        "model",
        "voice",
        "voice_id",
        "instructions",
        "speed",
        "language",
        "output_format",
        "provider_options",
    ]
    side_effects = ["paid remote speech generation via the Vercel AI Gateway", "writes audio file to output_path"]
    user_visible_verification = ["Listen to the audio for intelligibility, pronunciation and tone"]

    def get_status(self) -> ToolStatus:
        return ToolStatus.AVAILABLE if gw.is_available() else ToolStatus.UNAVAILABLE

    def build_request(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """The JSON request for ``gateway.mjs speech``. Raises ValueError on a bad request."""
        text = inputs.get("text")
        if not text:
            raise ValueError("text is required")
        model = inputs.get("model") or DEFAULT_MODEL
        is_gemini = model.startswith("google/gemini")
        default_ext = ".wav" if is_gemini else ".mp3"
        request: dict[str, Any] = {
            "model": model,
            "text": text,
            "output_path": str(Path(inputs.get("output_path") or f"vercel_gateway_tts{default_ext}").resolve()),
        }
        voice = inputs.get("voice") or inputs.get("voice_id") or (DEFAULT_GEMINI_VOICE if is_gemini else None)
        if voice:
            request["voice"] = voice
        for key in ("instructions", "speed", "language", "provider_options"):
            if inputs.get(key) is not None:
                request[key] = inputs[key]
        output_format = str(inputs.get("output_format") or "")
        if output_format:
            # Selector-style formats such as "mp3_44100_128" reduce to the container name.
            request["output_format"] = next(
                (name for name in ("mp3", "wav", "opus", "aac", "flac", "pcm") if output_format.startswith(name)),
                output_format,
            )
        return request

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        if inputs.get("operation") == "list_models":
            return 0.0
        entry = gw.model_entry(inputs.get("model") or DEFAULT_MODEL)
        cost, _basis = gw.speech_cost(entry, inputs.get("text") or "")
        return round(cost, 6)

    def _list_models(self) -> ToolResult:
        rows = [
            {"model": m["id"], "name": m.get("name"), "tags": m.get("tags"), "pricing": m.get("pricing")}
            for m in gw.models_of_type("speech")
            if not {"music", "sound-effects"} & set(m.get("tags") or [])
        ]
        if not rows:
            return ToolResult(success=False, error="Vercel AI Gateway catalogue unavailable")
        return ToolResult(success=True, data={"provider": self.provider, "models": rows})

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        if inputs.get("operation") == "list_models":
            return self._list_models()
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
            reply = gw.run_cli("speech", request, timeout=300)
        except (gw.GatewayError, gw.GatewaySetupError) as exc:
            data: dict[str, Any] = {"provider": self.provider, "model": request["model"]}
            if isinstance(exc, gw.GatewayError):
                data["gateway_error"] = exc.error
            return ToolResult(
                success=False,
                data=data,
                error=f"Vercel AI Gateway speech generation failed: {exc}",
                duration_seconds=round(time.time() - start, 2),
            )

        outputs = [o["path"] for o in reply.get("outputs", [])]
        output = outputs[0] if outputs else None
        audio_duration = None
        if output:
            try:
                from tools.analysis.audio_probe import probe_duration

                audio_duration = probe_duration(output)
            except Exception:
                audio_duration = None
        actual = gw.reported_cost(reply)
        warnings = list(reply.get("warnings", []))
        if request["model"].startswith("google/gemini") and request.get("speed") not in (None, 1, 1.0):
            warnings.append({"type": "other", "message": "Gemini TTS ignores speed; direct the pace in instructions."})
        return ToolResult(
            success=True,
            data={
                "provider": self.provider,
                "model": request["model"],
                "voice": request.get("voice"),
                "instructions": request.get("instructions"),
                "text_length": len(request["text"]),
                "format": reply.get("format") or (Path(output).suffix.lstrip(".") if output else None),
                "audio_duration_seconds": round(audio_duration, 2) if audio_duration else None,
                "output": output,
                "warnings": warnings,
                "generation_ids": gw.generation_ids(reply),
                "estimated_cost_usd": estimate,
                "cost_status": "gateway_reported" if actual is not None else ("estimated" if estimate is not None else "unquoted"),
            },
            artifacts=outputs,
            cost_usd=actual if actual is not None else estimate,
            duration_seconds=round(time.time() - start, 2),
            model=request["model"],
        )
