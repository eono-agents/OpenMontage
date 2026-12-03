#!/usr/bin/env node
// OpenMontage <-> Vercel AI Gateway bridge.
//
// One small CLI on the AI SDK (`ai` package). The SDK routes plain model ids
// such as "klingai/kling-v2.6-i2v" through the Vercel AI Gateway and reads the
// AI_GATEWAY_API_KEY environment variable itself; this file never sees or
// prints the key.
//
// Usage:   node gateway.mjs <video|image|speech|music|models>  < request.json
// Output:  one JSON object on stdout.
//          Success: {"ok": true, "command": ..., "model": ..., "outputs": [...], ...}
//          Failure: {"ok": false, "error": {"type", "message", ...}} and exit code
//                   2 for an invalid request, 1 for a provider/gateway failure.

import { experimental_generateVideo, generateImage, generateSpeech, generateText } from 'ai';
import { mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const CATALOG_URL = 'https://ai-gateway.vercel.sh/v1/models';

class RequestError extends Error {
  constructor(message) {
    super(message);
    this.name = 'RequestError';
  }
}

const EXTENSIONS = {
  'image/png': '.png',
  'image/jpeg': '.jpg',
  'image/webp': '.webp',
  'image/gif': '.gif',
  'video/mp4': '.mp4',
  'video/quicktime': '.mov',
  'video/webm': '.webm',
  'audio/mpeg': '.mp3',
  'audio/mp3': '.mp3',
  'audio/wav': '.wav',
  'audio/x-wav': '.wav',
  'audio/wave': '.wav',
  'audio/ogg': '.ogg',
  'audio/flac': '.flac',
  'audio/aac': '.aac',
};

const IMAGE_MEDIA_TYPES = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
};

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  const raw = Buffer.concat(chunks).toString('utf8').trim();
  if (!raw) return {};
  try {
    return JSON.parse(raw);
  } catch (error) {
    throw new RequestError(`stdin is not valid JSON: ${error.message}`);
  }
}

function required(request, key) {
  const value = request[key];
  if (value === undefined || value === null || value === '') throw new RequestError(`"${key}" is required`);
  return value;
}

function readImage(file) {
  try {
    return readFileSync(file);
  } catch (error) {
    throw new RequestError(`cannot read image ${file}: ${error.code ?? error.message}`);
  }
}

// Hosted images are passed to the gateway as URLs; local files are sent inline.
function frameData(file) {
  return /^https?:\/\//i.test(file) ? file : readImage(file);
}

function imageMediaType(file) {
  return IMAGE_MEDIA_TYPES[path.extname(file).toLowerCase()] ?? 'image/png';
}

const SAME_EXTENSION = { '.jpeg': '.jpg' };

// The first file keeps the requested path; extra files get _2, _3 ... so none overwrites another.
// The extension follows the bytes the model returned (a JPEG is never saved as .png); the
// requested extension is kept only when the media type is unknown or already matches it.
function outputPath(base, index, mediaType) {
  const requested = path.extname(base);
  const actual = EXTENSIONS[mediaType];
  const normalized = SAME_EXTENSION[requested.toLowerCase()] ?? requested.toLowerCase();
  const ext = actual && actual !== normalized ? actual : requested || '.bin';
  const stem = requested ? base.slice(0, -requested.length) : base;
  return index === 0 ? `${stem}${ext}` : `${stem}_${index + 1}${ext}`;
}

function writeOutputs(base, files) {
  mkdirSync(path.dirname(path.resolve(base)), { recursive: true });
  return files.map((file, index) => {
    const target = outputPath(base, index, file.mediaType);
    writeFileSync(target, file.uint8Array);
    return { path: path.resolve(target), media_type: file.mediaType, bytes: statSync(target).size };
  });
}

function warningsOf(result) {
  return (result.warnings ?? []).map((warning) => ({ ...warning }));
}

async function image(request) {
  const model = required(request, 'model');
  const prompt = required(request, 'prompt');
  const base = required(request, 'output_path');
  const references = request.reference_images ?? [];
  const providerOptions = request.provider_options;

  if (request.api === 'language') {
    // Multimodal language models (for example Gemini image models) answer with image files.
    const result = await generateText({
      model,
      maxRetries: request.max_retries ?? 2,
      providerOptions,
      messages: [
        {
          role: 'user',
          content: [
            ...references.map((file) => ({ type: 'file', mediaType: imageMediaType(file), data: readImage(file) })),
            { type: 'text', text: prompt },
          ],
        },
      ],
    });
    const images = result.files.filter((file) => file.mediaType.startsWith('image/'));
    if (!images.length) throw new Error(`model returned no image${result.text ? `: ${result.text.slice(0, 500)}` : ''}`);
    return {
      outputs: writeOutputs(base, images),
      text: result.text || undefined,
      usage: result.usage,
      provider_metadata: result.providerMetadata,
      warnings: warningsOf(result),
    };
  }

  const imagePrompt = references.length
    ? { text: prompt, images: references.map(readImage), ...(request.mask ? { mask: readImage(request.mask) } : {}) }
    : prompt;
  const result = await generateImage({
    model,
    prompt: imagePrompt,
    n: request.n ?? 1,
    size: request.size,
    aspectRatio: request.aspect_ratio,
    seed: request.seed,
    maxRetries: request.max_retries ?? 2,
    providerOptions,
  });
  return {
    outputs: writeOutputs(base, result.images),
    usage: result.usage,
    provider_metadata: result.calls.map((call) => call.providerMetadata).filter(Boolean),
    warnings: warningsOf(result),
  };
}

async function video(request) {
  const model = required(request, 'model');
  const base = required(request, 'output_path');
  const frameImages = [];
  if (request.first_frame) frameImages.push({ image: frameData(request.first_frame), frameType: 'first_frame' });
  if (request.last_frame) frameImages.push({ image: frameData(request.last_frame), frameType: 'last_frame' });
  if (!request.prompt && !frameImages.length) throw new RequestError('"prompt" or "first_frame" is required');

  const result = await experimental_generateVideo({
    model,
    prompt: request.prompt ?? '',
    n: request.n ?? 1,
    aspectRatio: request.aspect_ratio,
    resolution: request.resolution,
    duration: request.duration,
    fps: request.fps,
    seed: request.seed,
    generateAudio: request.generate_audio,
    frameImages: frameImages.length ? frameImages : undefined,
    inputReferences: request.reference_images?.length ? request.reference_images.map(frameData) : undefined,
    providerOptions: request.provider_options,
    maxRetries: request.max_retries ?? 0,
    poll: { timeoutMs: request.timeout_ms ?? 900_000 },
  });
  return {
    outputs: writeOutputs(base, result.videos),
    provider_metadata: result.providerMetadata,
    warnings: warningsOf(result),
  };
}

async function speech(request) {
  const model = required(request, 'model');
  const text = required(request, 'text');
  const base = required(request, 'output_path');
  const result = await generateSpeech({
    model,
    text,
    voice: request.voice,
    instructions: request.instructions,
    speed: request.speed,
    language: request.language,
    outputFormat: request.output_format,
    providerOptions: request.provider_options,
    maxRetries: request.max_retries ?? 2,
  });
  const audio = result.audio;
  const mediaType = audio.mediaType || `audio/${audio.format}`;
  return {
    outputs: writeOutputs(base, [{ mediaType, uint8Array: audio.uint8Array }]),
    format: audio.format,
    provider_metadata: result.providerMetadata,
    warnings: warningsOf(result),
  };
}

// ElevenLabs music is a speech model on the gateway; its length and vocals are provider options.
async function music(request) {
  const providerOptions = { ...(request.provider_options ?? {}) };
  const elevenlabs = { ...(providerOptions.elevenlabs ?? {}) };
  if (request.duration_seconds !== undefined) elevenlabs.musicLengthMs = Math.round(request.duration_seconds * 1000);
  if (request.force_instrumental !== undefined) elevenlabs.forceInstrumental = request.force_instrumental;
  providerOptions.elevenlabs = elevenlabs;
  return speech({ ...request, text: request.prompt ?? request.text, provider_options: providerOptions });
}

async function models(request) {
  const response = await fetch(CATALOG_URL);
  if (!response.ok) throw new Error(`catalogue request failed with HTTP ${response.status}`);
  const { data } = await response.json();
  const rows = data
    .filter((model) => !request.type || model.type === request.type)
    .map((model) => ({
      id: model.id,
      name: model.name,
      type: model.type,
      tags: model.tags,
      pricing: model.pricing,
      video_capabilities: model.video_capabilities,
    }));
  return { models: rows };
}

const COMMANDS = { video, image, speech, music, models };

function describeError(error) {
  const out = {
    type: error?.name ?? 'Error',
    message: String(error?.message ?? error),
  };
  for (const [from, to] of [
    ['statusCode', 'status_code'],
    ['generationId', 'generation_id'],
    ['isRetryable', 'retryable'],
  ]) {
    if (error?.[from] !== undefined) out[to] = error[from];
  }
  if (error?.cause?.message && error.cause.message !== out.message) out.cause = String(error.cause.message);
  return out;
}

async function main() {
  const command = process.argv[2];
  const handler = COMMANDS[command];
  if (!handler) throw new RequestError(`unknown command "${command ?? ''}"; use one of ${Object.keys(COMMANDS).join(', ')}`);
  const request = await readStdin();
  const started = Date.now();
  const result = await handler(request);
  process.stdout.write(
    `${JSON.stringify({ ok: true, command, model: request.model, ...result, elapsed_ms: Date.now() - started })}\n`,
  );
}

main().catch((error) => {
  process.stdout.write(`${JSON.stringify({ ok: false, error: describeError(error) })}\n`);
  process.exitCode = error instanceof RequestError ? 2 : 1;
});
