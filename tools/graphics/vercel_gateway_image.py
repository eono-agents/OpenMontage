"""Image generation and editing through the Vercel AI Gateway.

Two kinds of gateway models make images:

- image models (catalogue type ``image``: FLUX, Seedream, Recraft, Grok, ...)
  run through the AI SDK's ``generateImage``; reference images make it an edit;
- multimodal language models that output images (Gemini image models) run
  through ``generateText`` and return image files; reference images are sent
  as message parts, which is how they edit and keep subjects consistent.

The tool picks the path from the catalogue (``api: auto``).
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

DEFAULT_MODEL = "google/gemini-3.1-flash-image"


class VercelGatewayImage(BaseTool):
    name = "vercel_gateway_image"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "image_generation"
    provider = "vercel_ai_gateway"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = ["env:AI_GATEWAY_API_KEY", "cmd:node"]
    install_instructions = gw.INSTALL_INSTRUCTIONS
    agent_skills = ["vercel-ai-gateway", "provider-model-refresh"]
    fallback_tools = ["openai_image", "flux_image", "google_imagen"]

    capabilities = ["generate_image", "text_to_image", "image_edit", "reference_images", "list_models"]
    supports = {
        "text_to_image": True,
        "image_edit": True,
        "reference_images": True,
        "multiple_outputs": True,
        "aspect_ratio": True,
        "live_catalog_pricing": True,
    }
    best_for = [
        "one key for Gemini, FLUX, Seedream, Recraft, GPT Image and Grok image models",
        "keyframes edited from a master frame so subjects stay consistent",
    ]
    not_good_for = ["offline generation"]

    input_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["generate", "list_models"],
                "default": "generate",
                "description": "list_models returns the gateway's image models and prices.",
            },
            "prompt": {"type": "string"},
            "model": {
                "type": "string",
                "default": DEFAULT_MODEL,
                "description": "Gateway model id, e.g. google/gemini-3.1-flash-image, bfl/flux-3-image-klein, bytedance/seedream-5.0-lite.",
            },
            "api": {
                "type": "string",
                "enum": ["auto", "image", "language"],
                "default": "auto",
                "description": "image = generateImage, language = generateText with image output. auto reads the catalogue.",
            },
            "reference_image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 16,
                "description": "Local images to edit or to keep consistent with (order matters for the prompt).",
            },
            "image_path": {"type": "string", "description": "Single source image; prepended to reference_image_paths."},
            "image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "image_selector alias; merged with reference_image_paths.",
            },
            "mask_path": {"type": "string", "description": "Inpainting mask (image models that support it)."},
            "n": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1},
            "size": {"type": "string", "description": "WIDTHxHEIGHT, e.g. 1024x1024 (image models)."},
            "aspect_ratio": {"type": "string", "description": "e.g. 16:9, 9:16, 1:1."},
            "seed": {"type": "integer"},
            "provider_options": {"type": "object", "description": "Passed through as AI SDK providerOptions."},
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=100, network_required=True)
    retry_policy = RetryPolicy(max_retries=0)
    idempotency_key_fields = [
        "prompt",
        "model",
        "api",
        "reference_image_paths",
        "image_path",
        "image_paths",
        "mask_path",
        "n",
        "size",
        "aspect_ratio",
        "seed",
        "provider_options",
    ]
    side_effects = ["paid remote generation via the Vercel AI Gateway", "writes image file(s) to output_path"]
    user_visible_verification = ["Inspect the image for prompt adherence and consistency with references"]

    def get_status(self) -> ToolStatus:
        return ToolStatus.AVAILABLE if gw.is_available() else ToolStatus.UNAVAILABLE

    @staticmethod
    def _references(inputs: dict[str, Any]) -> list[str]:
        paths = list(inputs.get("image_paths") or []) + list(inputs.get("reference_image_paths") or [])
        if inputs.get("image_path"):
            paths.insert(0, inputs["image_path"])
        return paths

    @staticmethod
    def resolve_api(inputs: dict[str, Any], model: str) -> str:
        api = inputs.get("api") or "auto"
        if api != "auto":
            return api
        try:
            entry = gw.model_entry(model)
        except PriceQuoteRequired:
            # Catalogue offline: Gemini image models are the language-model family.
            return "language" if model.startswith("google/gemini") else "image"
        return "language" if entry.get("type") == "language" else "image"

    def build_request(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """The JSON request for ``gateway.mjs image``. Raises ValueError on a bad request."""
        if not inputs.get("prompt"):
            raise ValueError("prompt is required")
        model = inputs.get("model") or DEFAULT_MODEL
        api = self.resolve_api(inputs, model)
        references = self._references(inputs)
        for path in [*references, inputs.get("mask_path")]:
            if path and not Path(path).is_file():
                raise ValueError(f"image not found: {path}")
        if inputs.get("mask_path") and not references:
            raise ValueError("mask_path requires a source image")
        if inputs.get("mask_path") and api == "language":
            raise ValueError("mask_path is only supported by image models (api=image)")

        request: dict[str, Any] = {
            "model": model,
            "api": api,
            "prompt": inputs["prompt"],
            "output_path": str(Path(inputs.get("output_path") or "vercel_gateway_image.png").resolve()),
        }
        if references:
            request["reference_images"] = [str(Path(p).resolve()) for p in references]
        options = {k: dict(v) if isinstance(v, dict) else v for k, v in (inputs.get("provider_options") or {}).items()}
        if api == "image":
            if inputs.get("mask_path"):
                request["mask"] = str(Path(inputs["mask_path"]).resolve())
            for key in ("n", "size", "aspect_ratio", "seed"):
                if inputs.get(key) is not None:
                    request[key] = inputs[key]
        elif inputs.get("aspect_ratio") and model.startswith("google/"):
            # Gemini image models take the aspect ratio through their image config.
            google = options.setdefault("google", {})
            google.setdefault("imageConfig", {}).setdefault("aspectRatio", inputs["aspect_ratio"])
        if options:
            request["provider_options"] = options
        return request

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        if inputs.get("operation") == "list_models":
            return 0.0
        model = inputs.get("model") or DEFAULT_MODEL
        entry = gw.model_entry(model)
        count = 1 if entry.get("type") == "language" else int(inputs.get("n", 1))
        return round(gw.image_price(entry, size=inputs.get("size")) * count, 4)

    def _list_models(self) -> ToolResult:
        rows = [
            {"model": m["id"], "name": m.get("name"), "api": "image", "pricing": m.get("pricing")}
            for m in gw.models_of_type("image")
        ] + [
            {"model": m["id"], "name": m.get("name"), "api": "language", "pricing": m.get("pricing")}
            for m in gw.image_output_models()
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
            reply = gw.run_cli("image", request, timeout=300)
        except (gw.GatewayError, gw.GatewaySetupError) as exc:
            data: dict[str, Any] = {"provider": self.provider, "model": request["model"]}
            if isinstance(exc, gw.GatewayError):
                data["gateway_error"] = exc.error
            return ToolResult(
                success=False,
                data=data,
                error=f"Vercel AI Gateway image generation failed: {exc}",
                duration_seconds=round(time.time() - start, 2),
            )

        outputs = [o["path"] for o in reply.get("outputs", [])]
        actual = gw.reported_cost(reply)
        return ToolResult(
            success=True,
            data={
                "provider": self.provider,
                "model": request["model"],
                "api": request["api"],
                "operation": "edit" if request.get("reference_images") else "generate",
                "prompt": request["prompt"],
                "output": outputs[0] if outputs else None,
                "outputs": outputs,
                "images_generated": len(outputs),
                "media_types": [o.get("media_type") for o in reply.get("outputs", [])],
                "model_text": reply.get("text"),
                "usage": reply.get("usage"),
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
