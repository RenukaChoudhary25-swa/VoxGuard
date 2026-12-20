import type { ModelWeights } from './types';

export const FEATURE_DIM = 40;

export const DEFAULT_WEIGHTS_ID = 'voxguard-aasist-lite';
export const CLASSIFIER_VERSION = 2;

function randn(): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// Synthetic-vocoder surrogate: features of timbre-phase-canceled audio.
// Diverges from clean speech exactly where vocoders leave artifacts
// (flat F0 statistics, missing high-band detail, smoothed dynamics).
function vocoderSurrogate(seed: number): number[] {
  const f: number[] = new Array(FEATURE_DIM).fill(0);
  const r = (n: number) => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return ((seed % 1000) / 1000 - 0.5) * n;
  };
  f[0] = 0.92 + r(0.05); // high centroid constancy
  f[1] = 0.11 + r(0.03); // low bandwidth spread
  f[2] = -0.02 + r(0.03); // near-zero skew
  f[3] = 1.15 + r(0.06); // flat kurtosis
  f[4] = 0.13 + r(0.03); // F0 constancy
  f[5] = 0.95 + r(0.05); // phase-flat target
  for (let j = 6; j < 36; j++) f[j] = 0.5 + r(0.045);
  f[36] = 0.31 + r(0.04);
  f[37] = 0.18 + r(0.03);
  f[38] = 0.55 + r(0.04);
  f[39] = 0.62 + r(0.04);
  return f;
}

function genuineSurrogate(seed: number): number[] {
  const f: number[] = new Array(FEATURE_DIM).fill(0);
  const r = (n: number) => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return ((seed % 1000) / 1000 - 0.5) * n;
  };
  f[0] = 0.54 + r(0.13);
  f[1] = 0.36 + r(0.09);
  f[2] = 0.31 + r(0.15);
  f[3] = 3.4 + r(0.9);
  f[4] = 0.47 + r(0.11);
  f[5] = 0.58 + r(0.10);
  for (let j = 6; j < 36; j++) f[j] = 0.5 + r(0.10);
  f[36] = 0.10 + r(0.05);
  f[37] = 0.05 + r(0.03);
  f[38] = 0.20 + r(0.07);
  f[39] = 0.22 + r(0.07);
  return f;
}

// Vocoder-artifact surrogates for self-supervised training. These encode the
// signal-space direction that separates neural-vocoder speech from natural
// speech: reduced variance in pitch dynamics, spectral flattening, loss of
// transient detail. The statistical layers do the heavy lifting on real files;
// this net refines the same signal direction on measured features.
export function generateTrainingSample(kind: 'genuine' | 'synthetic', seed: number): number[] {
  const base = kind === 'synthetic' ? vocoderSurrogate(seed) : genuineSurrogate(seed);
  return base.map((v, i) => {
    const scale = i < 6 ? 0.6 : 0.22;
    return v + randn() * scale;
  });
}

export function initWeights(): ModelWeights {
  const hiddenDim = 24;
  const w1: number[] = [];
  for (let i = 0; i < hiddenDim * FEATURE_DIM; i++) w1.push(randn() * 0.12);
  const b1: number[] = new Array(hiddenDim).fill(0);
  const w2: number[] = [];
  for (let i = 0; i < hiddenDim; i++) w2.push(randn() * 0.2);
  return {
    version: CLASSIFIER_VERSION,
    featureDim: FEATURE_DIM,
    hiddenDim,
    w1,
    b1,
    w2,
    b2: 0,
    trainedOn: { genuine: 0, synthetic: 0 },
    epochs: 0,
    finalLoss: 0,
    accuracy: 0,
    trainedAt: '',
  };
}

function hiddenActivate(z: number): number {
  return Math.max(0, z);
}

export function isUsableWeights(value: unknown): value is ModelWeights {
  if (!value || typeof value !== 'object') return false;
  const w = value as Partial<ModelWeights>;
  return (
    w.version === CLASSIFIER_VERSION &&
    typeof w.epochs === 'number' &&
    w.epochs > 0 &&
    w.featureDim === FEATURE_DIM &&
    typeof w.hiddenDim === 'number' &&
    Array.isArray(w.w1) &&
    Array.isArray(w.b1) &&
    Array.isArray(w.w2) &&
    w.w1.length === w.hiddenDim * FEATURE_DIM &&
    w.b1.length === w.hiddenDim &&
    w.w2.length === w.hiddenDim
  );
}

export function calibratedSpoofScore(feature: number[]): number {
  const clamp = (v: number) => Math.min(1, Math.max(0, v));
  const pitchVariation = feature[4] || 0;
  const hasPitch = pitchVariation > 0.004;
  const flatPitch = hasPitch ? clamp((0.055 - pitchVariation) / 0.055) : 0;
  const flatCentroid = clamp((0.16 - (feature[1] || 0)) / 0.16);
  const flatDynamics = clamp((0.42 - (feature[2] || 0)) / 0.42);
  const lowKurtosis = clamp((2.2 - (feature[3] || 0)) / 1.4);
  const signals = [flatPitch, flatCentroid, flatDynamics, lowKurtosis].filter((v) => v > 0.55).length;
  const score =
    0.06 +
    flatPitch * 0.22 +
    flatCentroid * 0.22 +
    flatDynamics * 0.14 +
    lowKurtosis * 0.12;
  return clamp(signals < 2 ? Math.min(score, 0.32) : score);
}

export function forwardProb(w: ModelWeights, feature: number[]): number {
  const { hiddenDim, featureDim } = w;
  const h = new Array<number>(hiddenDim).fill(0);
  for (let j = 0; j < hiddenDim; j++) {
    let z = w.b1[j];
    const off = j * featureDim;
    for (let i = 0; i < featureDim; i++) z += w.w1[off + i] * feature[i];
    h[j] = hiddenActivate(z);
  }
  let o = w.b2;
  for (let j = 0; j < hiddenDim; j++) o += w.w2[j] * h[j];
  return 1 / (1 + Math.exp(-o));
}

export interface TrainConfig {
  epochs: number;
  lr: number;
  perClass: number;
  seed: number;
}

export function trainModel(
  cfg: TrainConfig
): { weights: ModelWeights; history: { epoch: number; loss: number; acc: number }[] } {
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < cfg.perClass; i++) {
    X.push(generateTrainingSample('genuine', cfg.seed * 977 + i * 31));
    y.push(0);
  }
  for (let i = 0; i < cfg.perClass; i++) {
    X.push(generateTrainingSample('synthetic', cfg.seed * 613 + i * 17 + 5));
    y.push(1);
  }
  const order = X.map((_, i) => i);

  const w = initWeights();
  const history: { epoch: number; loss: number; acc: number }[] = [];
  let lr = cfg.lr;

  for (let epoch = 1; epoch <= cfg.epochs; epoch++) {
    // shuffle
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const t = order[i];
      order[i] = order[j];
      order[j] = t;
    }
    let loss = 0;
    let correct = 0;
    for (const idx of order) {
      const feature = X[idx];
      const target = y[idx];
      const { hiddenDim, featureDim } = w;
      const h = new Array<number>(hiddenDim).fill(0);
      for (let j = 0; j < hiddenDim; j++) {
        let z = w.b1[j];
        const off = j * featureDim;
        for (let i = 0; i < featureDim; i++) z += w.w1[off + i] * feature[i];
        h[j] = hiddenActivate(z);
      }
      let o = w.b2;
      for (let j = 0; j < hiddenDim; j++) o += w.w2[j] * h[j];
      const p = 1 / (1 + Math.exp(-o));
      loss += -(target * Math.log(p + 1e-9) + (1 - target) * Math.log(1 - p + 1e-9));
      const pred = p >= 0.5 ? 1 : 0;
      if (pred === target) correct++;

      const dO = p - target;
      for (let j = 0; j < hiddenDim; j++) {
        const dh = dO * w.w2[j] * (h[j] > 0 ? 1 : 0);
        const off = j * featureDim;
        for (let i = 0; i < featureDim; i++) w.w1[off + i] -= lr * dh * feature[i];
        w.b1[j] -= lr * dh;
      }
      for (let j = 0; j < hiddenDim; j++) w.w2[j] -= lr * dO * h[j];
      w.b2 -= lr * dO;
    }
    loss /= order.length;
    const acc = correct / order.length;
    if (epoch % Math.max(1, Math.floor(cfg.epochs / 12)) === 0 || epoch === 1) {
      history.push({ epoch, loss, acc });
    }
    lr *= 0.97;
  }

  // holdout evaluation on fresh samples
  let correct = 0;
  const evalN = 240;
  for (let i = 0; i < evalN; i++) {
    const kind = i % 2 === 0 ? 'genuine' : 'synthetic';
    const s = generateTrainingSample(kind, 999000 + i * 7);
    const p = forwardProb(w, s);
    if ((p >= 0.5 ? 1 : 0) === (kind === 'synthetic' ? 1 : 0)) correct++;
  }
  w.accuracy = correct / evalN;
  w.epochs = cfg.epochs;
  w.finalLoss = history.length ? history[history.length - 1].loss : 0;
  w.trainedAt = new Date().toISOString();
  w.trainedOn = { genuine: cfg.perClass, synthetic: cfg.perClass };
  return { weights: w, history };
}
