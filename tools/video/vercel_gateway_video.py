"""Video generation through the Vercel AI Gateway (one key, many video models).

Runs ``tools/_vercel_gateway/gateway.mjs`` (AI SDK ``experimental_generateVideo``)
and prices each call from the gateway's public model catalogue.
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

DEFAULT_TEXT_MODEL = "klingai/kling-v2.6-t2v"
# The gateway refuses async video jobs whose JSON is over 300 KB. Inline images
# are base64 (4/3 larger), so all local frames together must stay under this.
INLINE_IMAGE_BUDGET_BYTES = 210_000
MIN_FRAME_SIDE = 320
DEFAULT_IMAGE_MODEL = "klingai/kling-v2.6-i2v"

# Catalogue operation names, keyed by this tool's operation names.
CATALOG_OPERATIONS = {
    "text_to_video": "text-to-video",
    "image_to_video": "image-to-video",
    "first_last_frame": "first-last-frame",
    "reference_to_video": "reference-to-video",
}


def is_url(value: str) -> bool:
    return value.startswith(("https://", "http://"))


def fit_inline_image(path: str, max_bytes: int, workdir: Path) -> str:
    """Return ``path``, or a smaller JPEG copy of it that fits in ``max_bytes``.

    Quality is lowered first, then the image is scaled down, never below
    MIN_FRAME_SIDE on the short side (gateway models reject tiny frames).
    """
    source = Path(path)
    if source.stat().st_size <= max_bytes:
        return str(source.resolve())
    from PIL import Image

    with Image.open(source) as opened:
        image = opened.convert("RGB")
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / f"{source.stem}.inline.jpg"
    while True:
        for quality in (90, 80, 70, 60):
            image.save(target, "JPEG", quality=quality, optimize=True)
            if target.stat().st_size <= max_bytes:
                return str(target.resolve())
        width, height = image.size
        if min(width, height) * 0.8 < MIN_FRAME_SIDE:
            raise ValueError(
                f"{path} cannot be sent inline under {max_bytes} bytes; pass a hosted https:// URL instead"
            )
        image = image.resize((int(width * 0.8), int(height * 0.8)), Image.LANCZOS)


class VercelGatewayVideo(BaseTool):
    name = "vercel_gateway_video"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "vercel_ai_gateway"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = ["env:AI_GATEWAY_API_KEY", "cmd:node"]
    install_instructions = gw.INSTALL_INSTRUCTIONS
    agent_skills = ["vercel-ai-gateway", "ai-video-gen"]
    fallback_tools = ["kling_official_video", "seedance_video", "veo_video"]

    capabilities = [
        "text_to_video",
        "image_to_video",
        "first_last_frame",
        "reference_to_video",
        "list_models",
    ]
    supports = {
        "text_to_video": True,
        "image_to_video": True,
        "first_last_frame": True,
        "reference_image": True,
        "aspect_ratio": True,
        "native_audio": True,
        "live_catalog_pricing": True,
    }
    best_for = [
        "one key for Kling, Veo, Seedance, Wan, MiniMax, Grok and other video models",
        "first/last-frame clips that start and end on a given keyframe",
        "comparing video models without adding a provider account per vendor",
    ]
    not_good_for = [
        "offline generation",
        "models or options the gateway does not expose (check operation=list_models)",
    ]

    input_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["generate", "list_models", *CATALOG_OPERATIONS],
                "default": "generate",
                "description": (
                    "generate infers the operation from the frames given; text_to_video, image_to_video, "
                    "first_last_frame and reference_to_video pin it (as video_selector passes it). "
                    "list_models returns the gateway's video models with operations, durations and prices."
                ),
            },
            "prompt": {"type": "string", "description": "Motion and scene description."},
            "model": {
                "type": "string",
                "description": (
                    "Gateway model id, e.g. klingai/kling-v2.6-i2v, google/veo-3.1-fast-generate-001, "
                    "bytedance/seedance-2.0-fast. Default: klingai/kling-v2.6-t2v for text, "
                    "klingai/kling-v2.6-i2v when a frame is given."
                ),
            },
            "first_frame_path": {
                "type": "string",
                "description": "Local image or https:// URL used as the first frame (image-to-video). Large local images are re-encoded to fit the gateway's 300 KB inline limit.",
            },
            "image_path": {"type": "string", "description": "Alias for first_frame_path."},
            "reference_image_path": {"type": "string", "description": "video_selector alias for first_frame_path."},
            "reference_image_url": {"type": "string", "description": "video_selector alias: first frame as an https:// URL."},
            "last_frame_path": {"type": "string", "description": "Local image or https:// URL used as the last frame (needs first_frame_path)."},
            "last_image_path": {"type": "string", "description": "video_selector alias for last_frame_path."},
            "last_image_url": {"type": "string", "description": "video_selector alias: last frame as an https:// URL."},
            "reference_image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Reference images (local paths or https:// URLs) for reference-to-video models.",
            },
            "reference_image_urls": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Reference image URLs; merged with reference_image_paths.",
            },
            "duration": {
                "type": ["integer", "string"],
                "default": 5,
                "description": "Seconds (1-30, model dependent). A numeric string such as '5' is accepted.",
            },
            "aspect_ratio": {"type": "string", "description": "e.g. 16:9, 9:16, 1:1 (model dependent)."},
            "resolution": {"type": "string", "description": "e.g. 480p, 720p, 1080p (model dependent)."},
            "fps": {"type": "integer"},
            "seed": {"type": "integer"},
            "generate_audio": {"type": "boolean", "description": "Ask models with native audio to add sound."},
            "mode": {
                "type": "string",
                "description": "Provider quality mode (e.g. Kling std/pro). Sent as provider_options.<owner>.mode and used for pricing.",
            },
            "provider_options": {
                "type": "object",
                "description": "Passed through to the AI SDK as providerOptions, keyed by provider (e.g. {\"klingai\": {\"mode\": \"pro\"}}).",
            },
            "n": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1},
            "timeout_seconds": {"type": "integer", "default": 900},
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=500, network_required=True)
    retry_policy = RetryPolicy(max_retries=0, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = [
        "prompt",
        "model",
        "operation",
        "first_frame_path",
        "image_path",
        "reference_image_path",
        "reference_image_url",
        "last_frame_path",
        "last_image_path",
        "last_image_url",
        "reference_image_paths",
        "reference_image_urls",
        "duration",
        "aspect_ratio",
        "resolution",
        "fps",
        "seed",
        "generate_audio",
        "mode",
        "provider_options",
        "n",
    ]
    side_effects = ["paid remote generation via the Vercel AI Gateway", "writes video file(s) to output_path"]
    user_visible_verification = ["Watch the clip for motion coherence, frame continuity and prompt adherence"]

    # ---- status ----

    def get_status(self) -> ToolStatus:
        return ToolStatus.AVAILABLE if gw.is_available() else ToolStatus.UNAVAILABLE

    # ---- request building ----

    @staticmethod
    def _first_frame(inputs: dict[str, Any]) -> Optional[str]:
        for key in ("first_frame_path", "image_path", "reference_image_path", "reference_image_url"):
            if inputs.get(key):
                return inputs[key]
        return None

    @staticmethod
    def _last_frame(inputs: dict[str, Any]) -> Optional[str]:
        for key in ("last_frame_path", "last_image_path", "last_image_url"):
            if inputs.get(key):
                return inputs[key]
        return None

    @staticmethod
    def _references(inputs: dict[str, Any]) -> list[str]:
        return [*(inputs.get("reference_image_paths") or []), *(inputs.get("reference_image_urls") or [])]

    @staticmethod
    def _duration(inputs: dict[str, Any]) -> int:
        try:
            return int(float(str(inputs.get("duration", 5))))
        except ValueError as exc:
            raise ValueError(f"duration must be a number of seconds, got {inputs.get('duration')!r}") from exc

    def _model(self, inputs: dict[str, Any]) -> str:
        if inputs.get("model"):
            return inputs["model"]
        return DEFAULT_IMAGE_MODEL if self._first_frame(inputs) else DEFAULT_TEXT_MODEL

    def _operation(self, inputs: dict[str, Any]) -> str:
        if inputs.get("operation") in CATALOG_OPERATIONS:
            return inputs["operation"]
        if self._references(inputs):
            return "reference_to_video"
        if self._first_frame(inputs) and self._last_frame(inputs):
            return "first_last_frame"
        if self._first_frame(inputs):
            return "image_to_video"
        return "text_to_video"

    @staticmethod
    def _owner(model: str) -> str:
        return model.split("/", 1)[0]

    def _provider_options(self, inputs: dict[str, Any], model: str) -> Optional[dict[str, Any]]:
        options = {k: dict(v) if isinstance(v, dict) else v for k, v in (inputs.get("provider_options") or {}).items()}
        if inputs.get("mode"):
            owner = self._owner(model)
            options.setdefault(owner, {})
            options[owner].setdefault("mode", inputs["mode"])
        return options or None

    def _mode(self, inputs: dict[str, Any], model: str) -> Optional[str]:
        if inputs.get("mode"):
            return inputs["mode"]
        owner_options = (inputs.get("provider_options") or {}).get(self._owner(model)) or {}
        return owner_options.get("mode")

    def validate_against_catalog(self, inputs: dict[str, Any], model: str, operation: str) -> list[str]:
        """Problems with the request according to the model's catalogue entry.

        Returns an empty list when the catalogue is unavailable, so an offline
        catalogue never blocks generation; the gateway validates again.
        """
        try:
            entry = gw.model_entry(model)
        except PriceQuoteRequired:
            return []
        problems = []
        if entry.get("type") != "video":
            problems.append(f"{model} is a {entry.get('type')} model, not a video model")
            return problems
        caps = entry.get("video_capabilities") or {}
        ops = caps.get("supported_operations")
        if ops and CATALOG_OPERATIONS[operation] not in ops:
            problems.append(f"{model} does not support {CATALOG_OPERATIONS[operation]} (supports: {', '.join(ops)})")
        durations = caps.get("supported_durations_seconds")
        if durations and self._duration(inputs) not in durations:
            problems.append(f"{model} supports durations {durations}, not {self._duration(inputs)}")
        resolutions = caps.get("supported_resolutions")
        if resolutions and inputs.get("resolution") and inputs["resolution"] not in resolutions:
            problems.append(f"{model} supports resolutions {resolutions}, not {inputs['resolution']}")
        ratios = caps.get("supported_aspect_ratios")
        if ratios and inputs.get("aspect_ratio") and inputs["aspect_ratio"] not in ratios:
            problems.append(f"{model} supports aspect ratios {ratios}, not {inputs['aspect_ratio']}")
        return problems

    def build_request(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """The JSON request for ``gateway.mjs video``. Raises ValueError on a bad request."""
        model = self._model(inputs)
        first = self._first_frame(inputs)
        last = self._last_frame(inputs)
        references = self._references(inputs)
        if last and not first:
            raise ValueError("last_frame_path requires first_frame_path")
        if not inputs.get("prompt") and not first:
            raise ValueError("prompt or first_frame_path is required")
        operation = self._operation(inputs)
        if operation in ("image_to_video", "first_last_frame") and not first:
            raise ValueError(f"{operation} requires first_frame_path")
        if operation == "first_last_frame" and not last:
            raise ValueError("first_last_frame requires last_frame_path")
        if operation == "reference_to_video" and not references:
            raise ValueError("reference_to_video requires reference_image_paths")
        images = [p for p in [first, last, *references] if p]
        for path in images:
            if not is_url(path) and not Path(path).is_file():
                raise ValueError(f"image not found: {path}")
        problems = self.validate_against_catalog(inputs, model, operation)
        if problems:
            raise ValueError("; ".join(problems))

        request: dict[str, Any] = {
            "model": model,
            "prompt": inputs.get("prompt", ""),
            "duration": self._duration(inputs),
            "n": int(inputs.get("n", 1)),
            "output_path": str(Path(inputs.get("output_path") or "vercel_gateway_video.mp4").resolve()),
            "timeout_ms": int(inputs.get("timeout_seconds", 900)) * 1000,
        }
        # The AI SDK sends the first frame twice (as `image` and in `frameImages`),
        # so it counts double against the gateway's request size limit.
        weight = sum(1 for p in images if not is_url(p)) + (1 if first and not is_url(first) else 0)
        budget = INLINE_IMAGE_BUDGET_BYTES // max(weight, 1)
        workdir = Path(request["output_path"]).parent / ".vercel_gateway_inline"

        def prepare(path: str) -> str:
            return path if is_url(path) else fit_inline_image(path, budget, workdir)

        if first:
            request["first_frame"] = prepare(first)
        if last:
            request["last_frame"] = prepare(last)
        if references:
            request["reference_images"] = [prepare(p) for p in references]
        for key in ("aspect_ratio", "resolution", "fps", "seed", "generate_audio"):
            if inputs.get(key) is not None:
                request[key] = inputs[key]
        options = self._provider_options(inputs, model)
        if options:
            request["provider_options"] = options
        return {"operation": operation, "request": request}

    # ---- cost ----

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        if inputs.get("operation") == "list_models":
            return 0.0
        model = self._model(inputs)
        entry = gw.model_entry(model)
        per_second = gw.video_price_per_second(
            entry,
            resolution=inputs.get("resolution"),
            mode=self._mode(inputs, model),
            audio=inputs.get("generate_audio"),
        )
        return round(per_second * self._duration(inputs) * int(inputs.get("n", 1)), 4)

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 180.0

    # ---- execution ----

    def _list_models(self) -> ToolResult:
        rows = [
            {
                "model": m["id"],
                "name": m.get("name"),
                "operations": (m.get("video_capabilities") or {}).get("supported_operations"),
                "durations": (m.get("video_capabilities") or {}).get("supported_durations_seconds"),
                "resolutions": (m.get("video_capabilities") or {}).get("supported_resolutions"),
                "aspect_ratios": (m.get("video_capabilities") or {}).get("supported_aspect_ratios"),
                "native_audio": (m.get("video_capabilities") or {}).get("generate_audio"),
                "pricing": m.get("pricing"),
            }
            for m in gw.models_of_type("video")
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
            built = self.build_request(inputs)
        except ValueError as exc:
            return ToolResult(success=False, data={"provider": self.provider}, error=f"Invalid request: {exc}")
        request = built["request"]
        try:
            estimate: Optional[float] = self.estimate_cost(inputs)
        except PriceQuoteRequired:
            estimate = None

        try:
            reply = gw.run_cli("video", request, timeout=request["timeout_ms"] / 1000 + 120)
        except (gw.GatewayError, gw.GatewaySetupError) as exc:
            data: dict[str, Any] = {"provider": self.provider, "model": request["model"]}
            if isinstance(exc, gw.GatewayError):
                data["gateway_error"] = exc.error
            return ToolResult(
                success=False,
                data=data,
                error=f"Vercel AI Gateway video generation failed: {exc}",
                duration_seconds=round(time.time() - start, 2),
            )

        paths = [o["path"] for o in reply.get("outputs", [])]
        actual = gw.reported_cost(reply)
        cost = actual if actual is not None else estimate
        data = {
            "provider": self.provider,
            "model": request["model"],
            "operation": built["operation"],
            "prompt": request["prompt"],
            "duration": request["duration"],
            "output": paths[0] if paths else None,
            "output_path": paths[0] if paths else None,
            "video_paths": paths,
            "format": Path(paths[0]).suffix.lstrip(".") if paths else None,
            "warnings": reply.get("warnings", []),
            "generation_ids": gw.generation_ids(reply),
            "estimated_cost_usd": estimate,
            "cost_status": "gateway_reported" if actual is not None else ("estimated" if estimate is not None else "unquoted"),
        }
        try:
            from tools.video._shared import probe_output

            if paths:
                data.update(probe_output(Path(paths[0])))
        except Exception:
            pass
        return ToolResult(
            success=True,
            data=data,
            artifacts=paths,
            cost_usd=cost,
            duration_seconds=round(time.time() - start, 2),
            model=request["model"],
        )
