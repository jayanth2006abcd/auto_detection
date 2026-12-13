import { pipeline, env, RawImage } from '@huggingface/transformers';

env.allowLocalModels = false;

const IGNORED_PERSON_TERMS = new Set([
  'person',
  'people',
  'human',
  'man',
  'woman',
  'boy',
  'girl',
  'child',
  'baby',
  'pedestrian',
  'face',
  'human face',
  'crowd',
]);

let detector = null;
let loadingPromise = null;

function isPersonLabel(label) {
  const normalized = String(label || '').trim().toLowerCase();
  if (!normalized) return true;
  if (IGNORED_PERSON_TERMS.has(normalized)) return true;
  return /\b(person|people|human|man|woman|boy|girl|child|baby|pedestrian)\b/i.test(normalized);
}

async function detectWebGPU() {
  try {
    if (typeof navigator !== 'undefined' && navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      return Boolean(adapter);
    }
  } catch {
    // Ignore WebGPU probe failures and use WASM
  }
  return false;
}

async function ensureModelLoaded() {
  if (detector) return detector;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const progressByFile = new Map();

    const progress_callback = (info) => {
      if (info?.status === 'progress' && typeof info.progress === 'number') {
        progressByFile.set(info.file || 'model', info.progress);
        let sum = 0;
        for (const val of progressByFile.values()) sum += val;
        const avgProgress = Math.round(sum / progressByFile.size);
        self.postMessage({
          type: 'status',
          status: 'loading',
          progress: avgProgress,
        });
      }
    };

    const hasWebGPU = await detectWebGPU();
    const attempts = hasWebGPU
      ? [
          { device: 'webgpu', dtype: 'q8' },
          { device: 'webgpu' },
          { device: 'wasm', dtype: 'q8' },
          { device: 'wasm' },
        ]
      : [
          { device: 'wasm', dtype: 'q8' },
          { device: 'wasm' },
        ];

    let lastErr = null;
    for (const opts of attempts) {
      try {
        detector = await pipeline('zero-shot-object-detection', 'Xenova/owlvit-base-patch32', {
          ...opts,
          progress_callback,
        });
        self.postMessage({
          type: 'status',
          status: 'ready',
          backend: opts.device,
          progress: 100,
        });
        return detector;
      } catch (err) {
        lastErr = err;
        console.warn(`Open-vocab load attempt failed (${JSON.stringify(opts)}):`, err);
      }
    }

    throw lastErr || new Error('Failed to load open-vocabulary model');
  })();

  try {
    return await loadingPromise;
  } catch (err) {
    loadingPromise = null;
    throw err;
  }
}

self.addEventListener('message', async (event) => {
  const { type, payload } = event.data || {};

  if (type === 'init') {
    try {
      await ensureModelLoaded();
    } catch (err) {
      self.postMessage({
        type: 'status',
        status: 'error',
        message: err?.message || 'Failed to load open-vocab AI',
      });
    }
    return;
  }

  if (type === 'detect') {
    try {
      const pipe = await ensureModelLoaded();
      const { buffer, width, height, labels = [], threshold = 0.12 } = payload || {};
      const safeLabels = labels.filter((l) => !isPersonLabel(l));
      if (!buffer || !width || !height || safeLabels.length === 0) {
        self.postMessage({ type: 'detections', detections: [], elapsedMs: 0 });
        return;
      }

      const start = performance.now();
      const data = new Uint8ClampedArray(buffer);
      const image = new RawImage(data, width, height, 4);

      const results = await pipe(image, safeLabels, {
        threshold,
        top_k: 10,
        percentage: true,
      });

      const detections = (results || [])
        .filter((r) => r && !isPersonLabel(r.label))
        .map((r) => ({
          class: r.label,
          score: r.score,
          boxPct: r.box,
          source: 'open-vocab',
        }));

      self.postMessage({
        type: 'detections',
        detections,
        elapsedMs: Math.round(performance.now() - start),
      });
    } catch (err) {
      console.error('Open-vocab worker detect error:', err);
      self.postMessage({
        type: 'detections',
        detections: [],
        error: err?.message || 'Detection failed',
      });
    }
  }
});
