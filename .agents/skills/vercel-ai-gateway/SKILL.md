---
name: vercel-ai-gateway
description: |
  Generate video, images, speech and music through the Vercel AI Gateway with one key (`AI_GATEWAY_API_KEY`) using the `vercel_gateway_video`, `vercel_gateway_image`, `vercel_gateway_tts` and `vercel_gateway_music` tools. Covers choosing a model from the live catalogue, how each tool prices a call before it runs, first/last-frame video, keyframe edits with reference images, Gemini TTS style direction, ElevenLabs music length, and the gateway's limits.
---

# Vercel AI Gateway

The Vercel AI Gateway routes one API key to many model vendors (Kling, Veo,
Seedance, Wan, MiniMax, Grok, FLUX, Seedream, Recraft, Gemini, ElevenLabs,
OpenAI and more). OpenMontage calls it through the Vercel AI SDK: the four
`vercel_gateway_*` tools run `tools/_vercel_gateway/gateway.mjs`, a small Node
CLI, and the SDK reads `AI_GATEWAY_API_KEY` itself.

## Setup

| Item | Value |
|------|-------|
| Credential | `AI_GATEWAY_API_KEY` from https://vercel.com/docs/ai-gateway |
| Runtime | Node.js >= 22 on PATH (override with `OPENMONTAGE_NODE`) |
| Install | `npm ci` in `tools/_vercel_gateway` once (`make setup` does it) |
| Billing | Pay-as-you-go on the Vercel account that owns the key, at the catalogue price |

A tool is `available` only when the key is set, `node` is found and the SDK is
installed. Nothing is installed at runtime.

## Pick a model from the catalogue, not from memory

Model ids are plain strings such as `klingai/kling-v2.6-i2v`. The public
catalogue at https://ai-gateway.vercel.sh/v1/models lists every model with
its type, prices and, for video, the supported operations, durations,
resolutions and aspect ratios. Each tool except music exposes it:

```python
tool.execute({"operation": "list_models"})
```

`vercel_gateway_video` checks the request against the model's catalogue entry
before paying (operation, duration, resolution, aspect ratio) and refuses a
mismatch with a clear message.

## Cost

`estimate_cost()` and `dry_run()` read live prices from the catalogue (cached
for the process):

- video: price per second for the matching resolution, mode and audio row,
  times duration. With no resolution, mode or audio set, the most expensive
  matching row is used, so the estimate does not undershoot. Models billed in
  video tokens (Seedance 2.x) raise `PriceQuoteRequired`.
- image: price per image (size row when given). Token-only models (GPT Image)
  raise `PriceQuoteRequired`.
- speech: per input character, or for Gemini TTS audio output tokens
  (25 tokens per second, assumed 15 characters per second).
- music: price per output second times `duration_seconds`.

After the call, `cost_usd` is the cost the gateway reported for image, speech
and music (`data.cost_status: "gateway_reported"`). Video replies carry no cost,
so video keeps the catalogue estimate (`"estimated"`).

## Video (`vercel_gateway_video`)

- Text to video: `prompt`, `model`, `duration`, `aspect_ratio`, `resolution`.
- Image to video: add `first_frame_path`. Add `last_frame_path` for clips that
  must start and end on given keyframes (models listing `first-last-frame`).
  Using the same image for both makes a clip that can loop.
- Reference to video: `reference_image_paths` on models listing
  `reference-to-video`.
- Quality modes go through `mode` (e.g. Kling `std`/`pro`), which is also
  used for pricing; anything else goes through `provider_options`.
- The gateway refuses async video requests over 300 KB. Local frames are
  re-encoded as JPEG to fit (written next to the output in
  `.vercel_gateway_inline/`); pass a hosted `https://` URL to send a frame
  unchanged.

## Images (`vercel_gateway_image`)

- Image models (`type: image`, e.g. `bfl/flux-3-image-klein`,
  `bytedance/seedream-5.0-lite`) use `generateImage`; `size`, `aspect_ratio`,
  `n`, `seed` and `mask_path` apply.
- Gemini image models (e.g. `google/gemini-3.1-flash-image`, the default) use
  `generateText` and return image files. Send the master frame and the previous
  frame as `reference_image_paths` and describe only what changes; this keeps
  hands, props, light and camera identical across keyframes.
- The saved file takes the extension of the bytes the model returned (a JPEG
  is never written as `.png`); read `data.output` for the real path.

## Speech (`vercel_gateway_tts`)

- Default `google/gemini-3.8-flash-tts`, voice `Kore`, returns WAV. Direct the
  delivery in plain words with `instructions`. Gemini TTS ignores `speed`.
- Other speech models: `elevenlabs/eleven-v3`, `openai/tts-1-hd`,
  `fish-audio/s2-pro`, `microsoft/mai-voice-2.1`; set `voice` to that provider's
  voice name or id.

## Music (`vercel_gateway_music`)

- Default `elevenlabs/music-v2.5`, 3 to 600 seconds, instrumental by default
  (`force_instrumental`). Billed per output second.
- Describe mood, instruments and tempo; ask for a "seamless loop" when assembly
  will repeat the track.
