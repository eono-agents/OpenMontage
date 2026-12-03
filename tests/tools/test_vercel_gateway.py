"""Vercel AI Gateway tools: request building, catalogue pricing, availability, errors.

No network: the Node CLI is replaced by a fake ``run_cli`` and the public
catalogue by a fixture loaded into the client's in-memory cache.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools._vercel_gateway import client as gw
from tools.audio.vercel_gateway_music import VercelGatewayMusic
from tools.audio.vercel_gateway_tts import VercelGatewayTTS
from tools.base_tool import ToolStatus
from tools.graphics.vercel_gateway_image import VercelGatewayImage
from tools.provider_pricing import PriceQuoteRequired
from tools.tool_registry import ToolRegistry
from tools.video.vercel_gateway_video import VercelGatewayVideo, fit_inline_image

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "vercel_gateway_catalog.json"
TOOL_NAMES = {"vercel_gateway_video", "vercel_gateway_image", "vercel_gateway_tts", "vercel_gateway_music"}


@pytest.fixture(autouse=True)
def catalog(monkeypatch):
    models = json.loads(FIXTURE.read_text(encoding="utf-8"))["data"]
    monkeypatch.setattr(gw, "_fetch_catalog", lambda: models)
    gw.reset_catalog_cache()
    yield
    gw.reset_catalog_cache()


@pytest.fixture
def ready(monkeypatch, tmp_path):
    """Key set, node found, SDK installed."""
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "test-key")
    monkeypatch.setattr(gw, "node_binary", lambda: "/usr/bin/node")
    monkeypatch.setattr(gw, "sdk_installed", lambda: True)


@pytest.fixture
def fake_cli(monkeypatch):
    """Capture the CLI request and answer like gateway.mjs would."""
    calls = []

    def run(command, request, *, timeout=0):
        calls.append((command, request))
        out = Path(request["output_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"media")
        return {
            "ok": True,
            "command": command,
            "model": request["model"],
            "outputs": [{"path": str(out), "media_type": "application/octet-stream", "bytes": 5}],
            "warnings": [],
            "provider_metadata": [{"gateway": {"cost": "0.0123", "generationId": "gen_1"}}],
        }

    monkeypatch.setattr(gw, "run_cli", run)
    return calls


def _png(path: Path, size=(400, 400)) -> Path:
    from PIL import Image

    Image.new("RGB", size, (200, 80, 40)).save(path)
    return path


# ---- availability ----


def test_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.setattr(gw, "node_binary", lambda: "/usr/bin/node")
    monkeypatch.setattr(gw, "sdk_installed", lambda: True)
    assert VercelGatewayVideo().get_status() == ToolStatus.UNAVAILABLE
    assert "AI_GATEWAY_API_KEY" in gw.setup_problem()


def test_unavailable_without_node_or_sdk(monkeypatch):
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "test-key")
    monkeypatch.setattr(gw, "node_binary", lambda: None)
    monkeypatch.setattr(gw, "sdk_installed", lambda: True)
    assert VercelGatewayImage().get_status() == ToolStatus.UNAVAILABLE
    monkeypatch.setattr(gw, "node_binary", lambda: "/usr/bin/node")
    monkeypatch.setattr(gw, "sdk_installed", lambda: False)
    assert VercelGatewayTTS().get_status() == ToolStatus.UNAVAILABLE
    assert "npm ci" in gw.setup_problem()


def test_execute_reports_setup_problem_without_calling_cli(monkeypatch, fake_cli):
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    result = VercelGatewayMusic().execute({"prompt": "piano", "duration_seconds": 10})
    assert result.success is False
    assert "AI_GATEWAY_API_KEY" in result.error
    assert fake_cli == []


def test_registry_discovers_all_four(ready):
    registry = ToolRegistry()
    registry.discover()
    assert TOOL_NAMES <= set(registry.list_all())
    for name in TOOL_NAMES:
        tool = registry.get(name)
        assert tool.provider == "vercel_ai_gateway"
        assert tool.get_status() == ToolStatus.AVAILABLE
    assert {t.name for t in registry.get_by_provider("vercel_ai_gateway")} == TOOL_NAMES


def test_contract_fields():
    expected = {
        VercelGatewayVideo: "video_generation",
        VercelGatewayImage: "image_generation",
        VercelGatewayTTS: "tts",
        VercelGatewayMusic: "music_generation",
    }
    for cls, capability in expected.items():
        info = cls().get_info()
        assert info["capability"] == capability
        assert info["runtime"] == "api"
        assert "vercel-ai-gateway" in info["agent_skills"]
        assert set(cls.idempotency_key_fields) <= set(cls.input_schema["properties"])
        assert "output_path" not in cls.idempotency_key_fields


# ---- cost estimates from the catalogue ----


def test_video_cost_matches_resolution_row():
    tool = VercelGatewayVideo()
    inputs = {"model": "bytedance/seedance-v1.0-pro-fast", "prompt": "x", "duration": 5, "resolution": "480p"}
    assert tool.estimate_cost(inputs) == pytest.approx(0.0485)
    assert tool.estimate_cost({**inputs, "resolution": "1080p", "n": 2}) == pytest.approx(0.49)


def test_video_cost_uses_mode_and_audio_and_is_conservative_when_unset():
    tool = VercelGatewayVideo()
    base = {"model": "klingai/kling-v2.6-i2v", "duration": 10}
    assert tool.estimate_cost({**base, "mode": "std"}) == pytest.approx(0.42)
    assert tool.estimate_cost({**base, "mode": "pro", "generate_audio": False}) == pytest.approx(0.70)
    assert tool.estimate_cost({**base, "provider_options": {"klingai": {"mode": "pro"}}, "generate_audio": True}) == pytest.approx(1.40)
    # Nothing pinned: the highest matching row, so the estimate never undershoots.
    assert tool.estimate_cost(base) == pytest.approx(1.40)


def test_video_token_priced_model_needs_quote():
    with pytest.raises(PriceQuoteRequired):
        VercelGatewayVideo().estimate_cost({"model": "bytedance/seedance-2.0-fast", "duration": 5})
    dry = VercelGatewayVideo().dry_run({"model": "bytedance/seedance-2.0-fast", "duration": 5})
    assert dry["cost_status"] == "quote_required"


def test_unknown_model_or_offline_catalogue_needs_quote(monkeypatch):
    with pytest.raises(PriceQuoteRequired):
        VercelGatewayImage().estimate_cost({"model": "nobody/nothing"})

    def offline():
        raise OSError("network down")

    monkeypatch.setattr(gw, "_fetch_catalog", offline)
    gw.reset_catalog_cache()
    with pytest.raises(PriceQuoteRequired, match="catalogue unavailable"):
        VercelGatewayMusic().estimate_cost({"duration_seconds": 10})


def test_image_cost_per_image_and_size_row():
    tool = VercelGatewayImage()
    assert tool.estimate_cost({"model": "bfl/flux-3-image-klein"}) == pytest.approx(0.009)
    assert tool.estimate_cost({"model": "bfl/flux-3-image-klein", "size": "2048x2048", "n": 2}) == pytest.approx(0.028)
    # Gemini image models: one call, the catalogue's default per-image price.
    assert tool.estimate_cost({"model": "google/gemini-3.1-flash-lite-image", "n": 3}) == pytest.approx(0.034)
    with pytest.raises(PriceQuoteRequired):
        tool.estimate_cost({"model": "openai/gpt-image-2"})


def test_speech_cost_per_character_and_per_audio_token():
    tool = VercelGatewayTTS()
    text = "a" * 1000
    assert tool.estimate_cost({"model": "openai/tts-1-hd", "text": text}) == pytest.approx(0.03)
    # Gemini: 1000 chars / 15 cps * 25 tokens/s * $0.000009 + 250 input tokens * $0.0000005
    gemini = tool.estimate_cost({"model": "google/gemini-3.8-flash-tts", "text": text})
    assert gemini == pytest.approx(1000 / 15 * 25 * 0.000009 + 250 * 0.0000005, rel=1e-3)


def test_music_cost_per_second():
    assert VercelGatewayMusic().estimate_cost({"duration_seconds": 10}) == pytest.approx(0.025)
    assert VercelGatewayMusic().estimate_cost({"duration_seconds": 120}) == pytest.approx(0.30)


# ---- request building ----


def test_video_request_text_to_video_defaults(tmp_path):
    built = VercelGatewayVideo().build_request(
        {"prompt": "a fox", "mode": "pro", "output_path": str(tmp_path / "c.mp4"), "aspect_ratio": "9:16"}
    )
    request = built["request"]
    assert built["operation"] == "text_to_video"
    assert request["model"] == "klingai/kling-v2.6-t2v"
    assert request["duration"] == 5
    assert request["aspect_ratio"] == "9:16"
    assert request["provider_options"] == {"klingai": {"mode": "pro"}}
    assert "first_frame" not in request


def test_video_request_first_last_frame_and_url(tmp_path):
    first = _png(tmp_path / "a.png")
    built = VercelGatewayVideo().build_request(
        {
            "prompt": "loop",
            "first_frame_path": str(first),
            "last_frame_path": "https://example.com/b.png",
            "output_path": str(tmp_path / "c.mp4"),
        }
    )
    assert built["operation"] == "first_last_frame"
    assert built["request"]["model"] == "klingai/kling-v2.6-i2v"
    assert built["request"]["first_frame"] == str(first.resolve())
    assert built["request"]["last_frame"] == "https://example.com/b.png"


def test_video_request_rejected_by_catalogue_capabilities(tmp_path):
    tool = VercelGatewayVideo()
    with pytest.raises(ValueError, match="does not support first-last-frame"):
        tool.build_request(
            {
                "model": "bytedance/seedance-v1.0-pro-fast",
                "first_frame_path": str(_png(tmp_path / "a.png")),
                "last_frame_path": str(_png(tmp_path / "b.png")),
            }
        )
    with pytest.raises(ValueError, match="durations"):
        tool.build_request({"model": "klingai/kling-v2.6-t2v", "prompt": "x", "duration": 7})
    with pytest.raises(ValueError, match="last_frame_path requires"):
        tool.build_request({"prompt": "x", "last_frame_path": str(_png(tmp_path / "c.png"))})


def test_large_local_frame_is_shrunk_to_fit(tmp_path):
    import os

    big = tmp_path / "big.png"
    from PIL import Image

    Image.frombytes("RGB", (1200, 1200), os.urandom(1200 * 1200 * 3)).save(big)
    assert big.stat().st_size > 200_000
    fitted = Path(fit_inline_image(str(big), 100_000, tmp_path / "inline"))
    assert fitted != big and fitted.stat().st_size <= 100_000
    small = _png(tmp_path / "small.png")
    assert fit_inline_image(str(small), 100_000, tmp_path / "inline") == str(small.resolve())


def test_image_request_picks_api_from_catalogue(tmp_path):
    tool = VercelGatewayImage()
    ref = _png(tmp_path / "ref.png")
    language = tool.build_request(
        {"prompt": "make it blue", "reference_image_paths": [str(ref)], "aspect_ratio": "16:9", "output_path": str(tmp_path / "o.png")}
    )
    assert language["api"] == "language"
    assert language["reference_images"] == [str(ref.resolve())]
    assert language["provider_options"] == {"google": {"imageConfig": {"aspectRatio": "16:9"}}}
    image = tool.build_request({"prompt": "fox", "model": "bfl/flux-3-image-klein", "size": "1024x1024", "n": 2})
    assert image["api"] == "image"
    assert image["size"] == "1024x1024" and image["n"] == 2
    with pytest.raises(ValueError, match="mask_path"):
        tool.build_request({"prompt": "x", "mask_path": str(ref), "image_path": str(ref)})


def test_tts_request_defaults_to_gemini_wav_and_voice():
    request = VercelGatewayTTS().build_request({"text": "Hello", "instructions": "warm"})
    assert request["model"] == "google/gemini-3.8-flash-tts"
    assert request["voice"] == "Kore"
    assert request["output_path"].endswith(".wav")
    assert request["instructions"] == "warm"
    other = VercelGatewayTTS().build_request({"text": "Hello", "model": "openai/tts-1-hd"})
    assert "voice" not in other and other["output_path"].endswith(".mp3")


def test_music_request_validates_duration():
    tool = VercelGatewayMusic()
    request = tool.build_request({"prompt": "piano", "duration_seconds": 10})
    assert request["duration_seconds"] == 10.0 and request["force_instrumental"] is True
    with pytest.raises(ValueError, match="between"):
        tool.build_request({"prompt": "piano", "duration_seconds": 1})


# ---- execution and errors ----


def test_execute_uses_gateway_reported_cost(ready, fake_cli, tmp_path):
    result = VercelGatewayMusic().execute(
        {"prompt": "piano", "duration_seconds": 10, "output_path": str(tmp_path / "m.mp3")}
    )
    assert result.success, result.error
    command, request = fake_cli[0]
    assert command == "music" and request["duration_seconds"] == 10.0
    assert result.cost_usd == pytest.approx(0.0123)
    assert result.data["cost_status"] == "gateway_reported"
    assert result.data["estimated_cost_usd"] == pytest.approx(0.025)
    assert result.data["generation_ids"] == ["gen_1"]
    assert result.artifacts == [str(tmp_path / "m.mp3")]


def test_execute_video_falls_back_to_estimate(ready, monkeypatch, tmp_path):
    def run(command, request, *, timeout=0):
        Path(request["output_path"]).write_bytes(b"v")
        return {"ok": True, "outputs": [{"path": request["output_path"]}], "provider_metadata": {}}

    monkeypatch.setattr(gw, "run_cli", run)
    result = VercelGatewayVideo().execute(
        {"model": "bytedance/seedance-v1.0-pro-fast", "prompt": "x", "resolution": "480p", "output_path": str(tmp_path / "v.mp4")}
    )
    assert result.success, result.error
    assert result.cost_usd == pytest.approx(0.0485)
    assert result.data["cost_status"] == "estimated"
    assert result.data["operation"] == "text_to_video"


def test_invalid_request_never_calls_cli(ready, fake_cli):
    result = VercelGatewayVideo().execute({"model": "klingai/kling-v2.6-t2v", "prompt": "x", "duration": 7})
    assert result.success is False and result.error.startswith("Invalid request")
    assert fake_cli == []


def test_cli_error_is_mapped(ready, monkeypatch):
    def run(command, request, *, timeout=0):
        return gw.parse_cli_output(
            json.dumps(
                {
                    "ok": False,
                    "error": {"type": "GatewayRateLimitError", "message": "Rate limit exceeded", "status_code": 429, "retryable": True},
                }
            ),
            "",
            1,
        )

    monkeypatch.setattr(gw, "run_cli", run)
    result = VercelGatewayTTS().execute({"text": "hello"})
    assert result.success is False
    assert "GatewayRateLimitError Rate limit exceeded (HTTP 429)" in result.error
    assert result.data["gateway_error"]["retryable"] is True


def test_parse_cli_output_without_json():
    with pytest.raises(gw.GatewayError, match="returned no JSON"):
        gw.parse_cli_output("", "node: bad option", 9)
    assert gw.parse_cli_output('noise\n{"ok": true, "outputs": []}\n', "", 0)["ok"] is True


def test_list_models_reads_catalogue():
    result = VercelGatewayVideo().execute({"operation": "list_models"})
    assert result.success
    ids = {row["model"] for row in result.data["models"]}
    assert "klingai/kling-v2.6-i2v" in ids
    images = VercelGatewayImage().execute({"operation": "list_models"}).data["models"]
    assert {row["api"] for row in images} == {"image", "language"}
    speech = VercelGatewayTTS().execute({"operation": "list_models"}).data["models"]
    assert "elevenlabs/music-v2.5" not in {row["model"] for row in speech}


# ---- selector routing ----


def test_video_selector_routes_first_last_frame(ready, fake_cli, tmp_path):
    from tools.tool_registry import registry
    from tools.video.video_selector import VideoSelector

    registry.discover()
    first = _png(tmp_path / "a.png")
    last = _png(tmp_path / "b.png")
    result = VideoSelector().execute(
        {
            "prompt": "the fox turns",
            "preferred_provider": "vercel_ai_gateway",
            "operation": "image_to_video",
            "reference_image_path": str(first),
            "last_image_path": str(last),
            "duration": "5",
            "output_path": str(tmp_path / "v.mp4"),
        }
    )
    assert result.success, result.error
    assert result.data["selected_tool"] == "vercel_gateway_video"
    command, request = fake_cli[-1]
    assert command == "video"
    assert request["first_frame"] == str(first.resolve())
    assert request["last_frame"] == str(last.resolve())
    assert request["duration"] == 5


def test_image_and_tts_selectors_route_to_gateway(ready, fake_cli, tmp_path):
    from tools.audio.tts_selector import TTSSelector
    from tools.graphics.image_selector import ImageSelector
    from tools.tool_registry import registry

    registry.discover()
    ref = _png(tmp_path / "ref.png")
    image = ImageSelector().execute(
        {
            "prompt": "same scene, blue fox",
            "preferred_provider": "vercel_ai_gateway",
            "image_paths": [str(ref)],
            "output_path": str(tmp_path / "i.png"),
        }
    )
    assert image.success, image.error
    assert image.data["selected_tool"] == "vercel_gateway_image"
    assert fake_cli[-1][1]["reference_images"] == [str(ref.resolve())]

    speech = TTSSelector().execute(
        {
            "text": "Hello there.",
            "preferred_provider": "vercel_ai_gateway",
            "voice_id": "Puck",
            "output_path": str(tmp_path / "s.wav"),
        }
    )
    assert speech.success, speech.error
    assert fake_cli[-1][0] == "speech"
    assert fake_cli[-1][1]["voice"] == "Puck"
