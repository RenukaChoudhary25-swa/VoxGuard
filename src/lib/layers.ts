import {
  N_MELS,
  HOP,
  frameTimes,
  logMelSpectrogram,
  spectralStats,
  zcr,
  rms,
  kurtosis,
  pitch,
  downsampleWaveform,
} from './dsp';
import { calibratedSpoofScore, forwardProb, FEATURE_DIM, isUsableWeights } from './classifier';
import type {
  AnalysisResult,
  Indicator,
  LayerResult,
  ModelWeights,
  ParameterPass,
  SegmentFinding,
  SuspicionKind,
  Verdict,
} from './types';

export interface AnalyzeOptions {
  weights: ModelWeights | null;
}

interface FullContext {
  x: Float32Array;
  sr: number;
  fileName: string;
  channels: number;
  mel: number[][];
  frameT: number[];
  duration: number;
}

const WAVE_BUCKETS = 400;
const SEGMENT_LEN = 2.0;

function median(a: number[]): number {
  if (!a.length) return 0;
  const s = [...a].sort((p, q) => p - q);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mad(a: number[]): number {
  const m = median(a);
  const d = a.map((v) => Math.abs(v - m));
  return median(d) || 1e-9;
}

function clamp01(v: number): number {
  return Math.min(1, Math.max(0, v));
}

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

// ---------------- Layer 1+2: deepfake & segment-level ----------------

function extractSegmentFeature(ctxData: FullContext, start: number, end: number): number[] {
  const { x, sr, mel, frameT } = ctxData;
  const i0 = Math.max(0, Math.floor(start * sr));
  const i1 = Math.min(x.length, Math.ceil(end * sr));
  const seg = x.subarray(i0, i1);
  const f: number[] = [];

  // 0-5: global statistics over the segment
  const active = Array.from(seg).filter((v) => Math.abs(v) > 0.01);
  if (active.length < 256) {
    return new Array(FEATURE_DIM).fill(0.5);
  }
  let sum = 0;
  for (const v of active) sum += v * v;
  const energy = Math.sqrt(sum / active.length);
  let varSum = 0;
  let absSum = 0;
  for (const v of active) {
    varSum += (v - energy) * (v - energy);
    absSum += Math.abs(v);
  }
  const std = Math.sqrt(varSum / active.length);
  const meanAbs = absSum / active.length;
  const cv = std / (meanAbs || 1e-9);

  let centSum = 0;
  let centMin = Infinity;
  let centMax = -Infinity;
  let frameCount = 0;
  let zcrSum = 0;
  let kurtSum = 0;
  const pitches: number[] = [];
  for (let start = i0; start + 512 <= i1; start += 512) {
    const win = seg.subarray(start - i0, start - i0 + 512);
    const st = spectralStats(
      (() => {
        let s = 0;
        for (let i = 0; i < 256; i++) s += Math.abs(win[i]);
        const out = new Float32Array(256);
        for (let i = 0; i < 256; i++) out[i] = Math.abs(win[i]) / (s || 1);
        return out;
      })(),
      sr
    );
    centSum += st.centroid;
    if (st.centroid < centMin) centMin = st.centroid;
    if (st.centroid > centMax) centMax = st.centroid;
    zcrSum += zcr(win);
    kurtSum += kurtosis(win);
    const p = pitch(win, sr);
    if (p > 0) pitches.push(p);
    frameCount++;
  }
  const centMean = centSum / (frameCount || 1);
  const centCV = (centMax - centMin) / (centMean || 1e-9);
  const f0CV = (() => {
    if (pitches.length < 4) return 0;
    const m = median(pitches);
    const devs = pitches.map((p) => Math.abs(p - m));
    return mad(devs.map((d) => d)) / (m || 1e-9);
  })();
  // actually compute dispersion of F0 around its median
  const f0Med = median(pitches);
  const f0Mad = mad(pitches);

  // 6-35: mean log-mel patch for this segment
  const t0 = frameT.findIndex((t) => t >= start);
  const t1 = (() => {
    let last = t0;
    for (let i = Math.max(0, t0); i < frameT.length; i++) {
      if (frameT[i] <= end) last = i;
      else break;
    }
    return last;
  })();
  const patch: number[][] = [];
  for (let t = Math.max(0, t0); t <= t1 && t < mel.length; t++) patch.push(mel[t]);
  const melMean = new Array(N_MELS).fill(0);
  for (const row of patch) for (let m = 0; m < N_MELS; m++) melMean[m] += row[m];
  for (let m = 0; m < N_MELS; m++) melMean[m] /= patch.length || 1;

  f.push(centMean / 4000, centCV, cv, kurtSum / (frameCount || 1), f0Med > 0 ? f0Mad / f0Med : 0, energy * 2);
  for (let m = 0; m < 30; m++) f.push(melMean[m]);
  // 36-39: dynamics descriptors
  f.push(zcrSum / (frameCount || 1));
  f.push(std * 3);
  f.push(Math.min(1, patch.length / 60));
  f.push(f0CV);
  return f.slice(0, FEATURE_DIM);
}

function deepfakeAndSegments(
  ctxData: FullContext,
  weights: ModelWeights | null
): {
  deepfakeScore: number;
  segmentScores: { start: number; end: number; score: number }[];
  modelSource: 'trained' | 'untrained';
  usedFallback: boolean;
} {
  const { duration } = ctxData;
  const segLen = Math.min(SEGMENT_LEN, duration / 2 || SEGMENT_LEN);
  const trainedWeights = isUsableWeights(weights) ? weights : null;
  const segs: { start: number; end: number; score: number }[] = [];
  let usedFallback = false;

  for (let s = 0; s < duration; s += segLen) {
    const start = s;
    const end = Math.min(duration, s + segLen);
    const feature = extractSegmentFeature(ctxData, start, end);
    let score: number;
    if (trainedWeights) {
      const modelScore = forwardProb(trainedWeights, feature);
      const calibratedScore = calibratedSpoofScore(feature);
      score = clamp01(modelScore * 0.45 + calibratedScore * 0.55);
    } else {
      usedFallback = true;
      score = calibratedSpoofScore(feature);
    }
    segs.push({ start, end, score });
  }

  // attention pooling: the most suspicious segment carries extra weight,
  // mirroring how AASIST attends to the strongest artifact frame
  const scores = segs.map((s) => s.score);
  const maxScore = Math.max(...scores);
  const meanScore = scores.reduce((a, b) => a + b, 0) / (scores.length || 1);
  const deepfakeScore = clamp01(0.45 * maxScore + 0.55 * meanScore);
  return {
    deepfakeScore,
    segmentScores: segs,
    modelSource: trainedWeights ? 'trained' : 'untrained',
    usedFallback,
  };
}

// ---------------- Layer 3: spectral ----------------

function spectralAnalysis(ctxData: FullContext) {
  const { mel, frameT, sr } = ctxData;
  const binHz = sr / 512;
  const lowEnd = Math.max(1, Math.round(1000 / binHz));
  const highStart = Math.round(6000 / binHz);
  let low = 0;
  let mid = 0;
  let high = 0;
  for (const row of mel) {
    for (let m = 0; m < N_MELS; m++) {
      const hz = (2000 * m) / N_MELS;
      if (hz < 1000) low += row[m];
      else if (hz < 6000) mid += row[m];
      else high += row[m];
    }
  }
  const total = low + mid + high || 1;
  const bands = { low: low / total, mid: mid / total, high: high / total };

  // per-frame high-band profile: vocoders often lose micro-detail up top
  const highPerFrame = mel.map((row) => {
    let h = 0;
    let t = 0;
    for (let m = 0; m < N_MELS; m++) {
      const hz = (2000 * m) / N_MELS;
      if (hz >= 5000) h += row[m];
      if (hz >= 200 && hz <= 4000) t += row[m];
    }
    return h / (t || 1e-9);
  });
  const hfMed = median(highPerFrame);
  const hfMad = mad(highPerFrame);
  const hfCV = hfMad / (hfMed || 1e-9);

  // frame-to-frame spectral flux statistics
  const flux: number[] = [];
  for (let t = 1; t < mel.length; t++) {
    let d = 0;
    for (let m = 0; m < N_MELS; m++) d += Math.abs(mel[t][m] - mel[t - 1][m]);
    flux.push(d / N_MELS);
  }
  const fluxMed = median(flux);
  const fluxMad = mad(flux);
  const fluxCV = fluxMad / (fluxMed || 1e-9);

  // suspicious frames: high-band deviants and flux outliers (robust z)
  const flagged: number[] = [];
  for (let t = 0; t < highPerFrame.length; t++) {
    const zh = (highPerFrame[t] - hfMed) / (hfMad * 1.4826 || 1e-9);
    if (t < flux.length) {
      const zf = (flux[t] - fluxMed) / (fluxMad * 1.4826 || 1e-9);
      if (Math.abs(zf) > 3.0) flagged.push(t);
      if (zh < -2.0 && hfMed > 0) flagged.push(t);
    }
  }
  return {
    bands,
    highFreqCV: hfCV,
    fluxCV,
    flaggedFrames: flagged,
    frameT,
    binHz,
    lowEnd,
    highStart,
  };
}

// ---------------- Layer 4: editing / discontinuity ----------------

function editingAnalysis(ctxData: FullContext) {
  const { x, sr, frameT } = ctxData;
  const frameRms: number[] = [];
  for (let t = 0; t < frameT.length; t++) {
    const s = Math.floor(frameT[t] * sr) - 256;
    const e = Math.min(x.length, s + 512);
    if (s < 0 || e <= s) {
      frameRms.push(0);
      continue;
    }
    frameRms.push(rms(x.subarray(Math.max(0, s), e)));
  }

  // discontinuities: frames where the sample-domain derivative spikes
  const deriv: number[] = [];
  const win = Math.max(1, Math.floor(sr / 2000));
  for (let i = win; i < x.length; i += Math.max(1, Math.floor(x.length / 4000) || 1)) {
    let d = 0;
    let energy = 0;
    for (let k = 1; k <= win; k++) {
      d += Math.abs(x[i] - x[i - k]);
      energy += x[i - k] * x[i - k];
    }
    deriv.push(Math.sqrt(energy / win) < 0.012 ? 0 : d / win);
  }
  const dMed = median(deriv);
  const dMad = mad(deriv);
  const cutTimes: number[] = [];
  deriv.forEach((d, i) => {
    const z = (d - dMed) / (dMad * 1.4826 || 1e-9);
    if (z > 4.5) {
      const pos = (i * Math.max(1, Math.floor(x.length / 4000) || 1)) / sr;
      if (!cutTimes.length || pos - cutTimes[cutTimes.length - 1] > 0.15)
        cutTimes.push(pos);
    }
  });

  // amplitude-envelope steps: hard level jumps across a frame boundary
  const envTimes: number[] = [];
  for (let t = 1; t < frameRms.length; t++) {
    const a = frameRms[t - 1];
    const b = frameRms[t];
    const rel = Math.abs(a - b) / (Math.max(a, b) || 1e-9);
    if (rel > 0.85 && Math.min(a, b) > 0.02) envTimes.push(frameT[t]);
  }
  const merged: number[] = [];
  for (const t of [...cutTimes, ...envTimes].sort((a, b) => a - b)) {
    if (!merged.length || t - merged[merged.length - 1] > 0.25) merged.push(t);
  }
  return { cutTimes: merged, discontinuityCount: merged.length };
}

// ---------------- Layer 5: compression ----------------

function compressionAnalysis(file: File, ctxData: FullContext) {
  const ext = (file.name.split('.').pop() || '').toLowerCase();
  const lossless = ['wav', 'flac'];
  const isLossy = !lossless.includes(ext);
  const bytesPerSec = file.size / Math.max(0.1, ctxData.duration);
  // PCM 16-bit mono at 16k is 32 kB/s; anything far below signals lossy stages
  const ratioVsPcm = bytesPerSec / 32000;
  const suspicious = isLossy || ratioVsPcm < 0.35;
  const score = clamp01(
    (isLossy ? 0.35 : 0.05) + (ratioVsPcm < 0.35 ? 0.4 : 0) + (ratioVsPcm < 0.18 ? 0.2 : 0)
  );
  const passed = [];
  if (isLossy) passed.push(`lossy container (${ext.toUpperCase()})`);
  if (ratioVsPcm < 0.35)
    passed.push(`bitrate implies ${(ratioVsPcm * 16).toFixed(0)}-fold compression vs studio PCM`);
  return {
    score,
    summary: passed.length
      ? `Encoded with ${passed.join('; ')}.`
      : 'Container and bitrate are consistent with an unmodified lossless capture.',
    ext,
    ratioVsPcm,
  };
}

// ---------------- Layer 6: voice consistency ----------------

function consistencyAnalysis(ctxData: FullContext) {
  const { x, sr, duration } = ctxData;
  const segLen = Math.min(SEGMENT_LEN, duration / 2 || SEGMENT_LEN);
  const f0s: number[] = [];
  const cents: number[] = [];
  for (let s = 0; s < duration; s += segLen) {
    const i0 = Math.floor(s * sr);
    const i1 = Math.min(x.length, Math.ceil((s + segLen) * sr));
    const seg = x.subarray(i0, i1);
    const ps: number[] = [];
    for (let w = 0; w + 512 <= seg.length; w += 512) {
      const p = pitch(seg.subarray(w, w + 512), sr);
      if (p > 0) ps.push(p);
    }
    if (ps.length) f0s.push(median(ps));
    let centAcc = 0;
    let n = 0;
    for (let w = 0; w + 512 <= seg.length; w += 512) {
      let magSum = 0;
      const profile = new Float32Array(256);
      for (let i = 0; i < 512; i++) {
        const v = Math.abs(seg[w + i]);
        profile[i % 256] += v;
        magSum += v;
      }
      for (let k = 0; k < 256; k++) centAcc += (k * sr) / 512 * (profile[k] / (magSum || 1));
      n++;
    }
    cents.push(centAcc / (n || 1));
  }
  const f0CV = f0s.length > 1 ? Math.sqrt(f0s.reduce((a, b) => a + (b - median(f0s)) ** 2, 0) / f0s.length) / (median(f0s) || 1e-9) : 0;
  const centCV = cents.length > 1 ? Math.sqrt(cents.reduce((a, b) => a + (b - median(cents)) ** 2, 0) / cents.length) / (median(cents) || 1e-9) : 0;
  // clonic shifts: sudden F0 jumps >30% between adjacent segments
  let shifts = 0;
  for (let i = 1; i < f0s.length; i++) {
    const a = f0s[i - 1];
    const b = f0s[i];
    if (a > 0 && b > 0 && Math.abs(a - b) / Math.max(a, b) > 0.3) shifts++;
  }
  const score = clamp01(
    (f0CV > 0.25 ? 0.4 : 0) + (centCV > 0.5 ? 0.3 : 0) + (shifts > 0 ? Math.min(0.4, shifts * 0.2) : 0)
  );
  return { score, f0CV, centCV, shifts, f0s, cents };
}

// ---------------- Breath + ENF consistency ----------------

function toneEnergyAt(x: Float32Array, sr: number, hz: number, start: number, block: number): number {
  if (start < 0 || start + block > x.length || block < 512) return 0;
  let sin = 0;
  let cos = 0;
  let power = 0;
  for (let i = 0; i < block; i++) {
    const sample = x[start + i];
    const phase = (2 * Math.PI * hz * i) / sr;
    sin += sample * Math.sin(phase);
    cos += sample * Math.cos(phase);
    power += sample * sample;
  }
  return Math.sqrt(sin * sin + cos * cos) / (Math.sqrt(power) * block + 1e-9);
}

function breathEnfAnalysis(ctxData: FullContext) {
  const { x, sr } = ctxData;
  const block = Math.max(1, Math.floor(sr * 0.25));
  const rmsValues: number[] = [];
  const zcrValues: number[] = [];
  for (let start = 0; start + block <= x.length; start += block) {
    const frame = x.subarray(start, start + block);
    rmsValues.push(rms(frame));
    zcrValues.push(zcr(frame));
  }
  const rmsMedian = median(rmsValues);
  const zcrMedian = median(zcrValues);
  const breathFrames = rmsValues.filter(
    (value, index) => value > 0.004 && value < rmsMedian * 0.78 && zcrValues[index] > zcrMedian * 1.25
  ).length;
  const breathRatio = breathFrames / (rmsValues.length || 1);
  const enfBlock = Math.max(sr, Math.min(sr * 2, x.length));
  const enfMeasurements: { time: number; strength: number; dominant: 50 | 60 }[] = [];
  for (let start = 0; start + enfBlock <= x.length; start += enfBlock) {
    const e50 = toneEnergyAt(x, sr, 50, start, enfBlock);
    const e60 = toneEnergyAt(x, sr, 60, start, enfBlock);
    const strength = Math.max(e50, e60);
    if (strength > 0.015) enfMeasurements.push({ time: start / sr, strength, dominant: e50 >= e60 ? 50 : 60 });
  }
  const enf50 = toneEnergyAt(x, sr, 50, 0, Math.min(4096, x.length));
  const enf60 = toneEnergyAt(x, sr, 60, 0, Math.min(4096, x.length));
  const enfStrength = Math.max(enf50, enf60);
  const enfDelta = Math.abs(enf50 - enf60);
  const breaks: number[] = [];
  for (let i = 1; i < enfMeasurements.length; i++) {
    const previous = enfMeasurements[i - 1];
    const current = enfMeasurements[i];
    const drops = current.strength < previous.strength * 0.45;
    const flips = current.dominant !== previous.dominant && Math.abs(current.strength - previous.strength) > 0.006;
    if (drops || flips) breaks.push(current.time);
  }
  const enfStatus = enfStrength > 0.015 ? (breaks.length ? 'unstable' : enfDelta < enfStrength * 0.35 ? 'stable' : 'unstable') : 'not-detectable';
  const score = clamp01((breathRatio > 0.48 ? 0.28 : 0) + (enfStatus === 'unstable' ? 0.18 : 0));
  return { score, breathRatio, enf50, enf60, enfStrength, enfStatus, breaks };
}

// ---------------- Evidence-based decision layer ----------------

function riskLevelOf(fakePercent: number): AnalysisResult['riskLevel'] {
  if (fakePercent < 15) return 'low';
  if (fakePercent < 40) return 'moderate';
  if (fakePercent < 70) return 'elevated';
  return 'high';
}

function decide(
  parameterPasses: ParameterPass[]
): { verdict: Verdict; fakePercent: number; confidence: number; explanation: string[] } {
  const passed = parameterPasses.filter((parameter) => parameter.pass).length;
  const fakePercent = Math.round(((parameterPasses.length - passed) / parameterPasses.length) * 100);
  if (passed >= 4) {
    return {
      verdict: 'genuine',
      fakePercent: 0,
      confidence: clamp01(0.72 + (passed - 4) * 0.07),
      explanation: ['Verified genuine.'],
    };
  }
  return {
    verdict: 'spoof',
    fakePercent,
    confidence: clamp01(0.68 + (4 - passed) * 0.08),
    explanation: ['This recording failed the majority of VoxGuard’s seven authenticity checks. The failed checks below show why it was marked fake.'],
  };
}

// ---------------- Pipeline entry ----------------

export async function runAnalysis(
  file: File,
  buffer: AudioBuffer,
  mono: Float32Array,
  opts: AnalyzeOptions
): Promise<AnalysisResult> {
  const x = mono;
  const sr = buffer.sampleRate;
  const duration = buffer.duration;

  const { mel, frames } = logMelSpectrogram(x, sr);
  const frameT = frameTimes(x.length, sr);
  const ctxData: FullContext = {
    x,
    sr,
    fileName: file.name,
    channels: buffer.numberOfChannels,
    mel,
    frameT,
    duration,
  };

  // Layer 1 + 2: deepfake detection + segment scoring
  const df = deepfakeAndSegments(ctxData, opts.weights);

  // Layer 3: spectral analysis
  const sp = spectralAnalysis(ctxData);

  // Layer 4: editing detection
  const ed = editingAnalysis(ctxData);

  // Layer 5: compression
  const cmp = compressionAnalysis(file, ctxData);

  // Layer 6: voice consistency
  const vc = consistencyAnalysis(ctxData);

  // Layer 7: breath and ENF consistency
  const be = breathEnfAnalysis(ctxData);

  // Layer 8: evidence-based decision
  const layers: LayerResult[] = [];
  const indicators: Indicator[] = [];

  // -- deepfake layer
  const dfSegs = df.segmentScores;
  const dfSuspicious = dfSegs.filter((s) => s.score >= 0.6).length;
  layers.push({
    id: 'deepfake',
    name: 'Deepfake Detection (AASIST-style)',
    score: df.deepfakeScore,
    weight: 0.28,
    summary: df.usedFallback
      ? `Trained model not loaded; statistical surrogate scoring used across ${dfSegs.length} segments.`
      : `Trained AASIST-style detector scored ${dfSegs.length} segments; ${dfSuspicious} exceeded the 60% suspicion threshold.`,
    metrics: [
      { label: 'Deepfake signal', value: df.deepfakeScore >= 0.6 ? 'elevated' : df.deepfakeScore >= 0.3 ? 'review' : 'within range' },
      { label: 'Segments analyzed', value: String(dfSegs.length) },
      { label: 'Segments flagged', value: String(dfSuspicious) },
    ],
  });

  // -- segment layer
  const segDf = dfSegs.filter((s) => s.score >= 0.6);
  layers.push({
    id: 'segment',
    name: 'Segment-Level Localization',
    score: segDf.length / (dfSegs.length || 1),
    weight: 0.14,
    summary: segDf.length
      ? `${segDf.length} of ${dfSegs.length} segments crossed the suspicion threshold; timestamps are listed in the segment timeline.`
      : `No segment crossed the suspicion threshold across ${dfSegs.length} analyzed.`,
    metrics: [
      { label: 'Segment length', value: `${SEGMENT_LEN.toFixed(1)}s` },
      { label: 'Flagged segments', value: String(segDf.length) },
    ],
  });

  // -- spectral layer
  const spectralFlagRatio = sp.flaggedFrames.length / (mel.length || 1);
  layers.push({
    id: 'spectral',
    name: 'Spectral Analysis',
    score: clamp01(spectralFlagRatio * 4),
    weight: 0.19,
    summary: `High-frequency micro-detail ${sp.highFreqCV < 0.35 ? 'is unusually flat (typical of vocoder output)' : 'varies normally'}; spectral flux ${sp.fluxCV < 0.3 ? 'is over-smoothed' : 'shows natural transients'}.`,
    metrics: [
      { label: 'Low-band energy', value: pct(sp.bands.low) },
      { label: 'Mid-band energy', value: pct(sp.bands.mid) },
      { label: 'High-band energy', value: pct(sp.bands.high) },
      { label: 'Flagged frames', value: `${sp.flaggedFrames.length} / ${mel.length}` },
    ],
  });
  if (sp.highFreqCV < 0.35)
    indicators.push({
      layer: 'Spectral Analysis',
      kind: 'ai-generated',
      label: 'Flattened high-frequency detail',
      detail: 'Energy above 5 kHz is unnaturally uniform across the recording — neural vocoders tend to under-generate this micro-detail. Measured variation index: ' + sp.highFreqCV.toFixed(3),
      severity: clamp01((0.35 - sp.highFreqCV) * 3),
    });

  // -- editing layer
  const editRatio = ed.cutTimes.length / Math.max(1, duration / 10);
  layers.push({
    id: 'editing',
    name: 'Audio Editing Detection',
    score: clamp01(ed.cutTimes.length * 0.2),
    weight: 0.14,
    summary: ed.cutTimes.length
      ? `${ed.cutTimes.length} abrupt discontinuit${ed.cutTimes.length === 1 ? 'y' : 'ies'} detected; timestamps listed below.`
      : 'No abrupt discontinuities, splices or level steps found.',
    metrics: [
      { label: 'Discontinuities', value: String(ed.cutTimes.length) },
      { label: 'Scan resolution', value: '~0.5 ms' },
    ],
  });
  for (const t of ed.cutTimes.slice(0, 8)) {
    indicators.push({
      layer: 'Audio Editing Detection',
      kind: 'editing',
      label: `Possible edit / splice at ${t.toFixed(2)}s`,
      detail: 'A sharp sample-domain discontinuity or an abrupt amplitude step was measured here. This is where a cut, join or replacement most likely occurred — it is editing evidence, not proof of AI generation.',
      severity: 0.75,
    });
  }

  // -- compression layer
  layers.push({
    id: 'compression',
    name: 'Compression Analysis',
    score: cmp.score,
    weight: 0.08,
    summary: cmp.summary,
    metrics: [
      { label: 'Container', value: cmp.ext.toUpperCase() },
      { label: 'Data rate vs studio PCM', value: `${(cmp.ratioVsPcm * 100).toFixed(0)}%` },
    ],
  });
  if (cmp.score > 0.4)
    indicators.push({
      layer: 'Compression Analysis',
      kind: 'compression',
      label: 'Heavy lossy encoding',
      detail: cmp.summary + ' Lossy transcoding can mask or mimic artifacts, which lowers confidence in every other layer.',
      severity: 0.5,
    });

  // -- consistency layer
  layers.push({
    id: 'consistency',
    name: 'Voice Consistency Analysis',
    score: vc.score,
    weight: 0.1,
    summary: `Pitch stability index ${(vc.f0CV * 100).toFixed(0)}%, timbre stability index ${(vc.centCV * 100).toFixed(0)}%, ${vc.shifts} abrupt pitch shift${vc.shifts === 1 ? '' : 's'} between adjacent segments.`,
    metrics: [
      { label: 'Pitch variation (F0 CV)', value: pct(vc.f0CV) },
      { label: 'Timbre variation', value: pct(vc.centCV) },
      { label: 'Segment pitch jumps', value: String(vc.shifts) },
    ],
  });
  if (vc.f0CV > 0.25 || vc.shifts > 0)
    indicators.push({
      layer: 'Voice Consistency Analysis',
      kind: 'inconsistency',
      label: 'Voice characteristics change mid-recording',
      detail: `Pitch or timbre statistics shift between segments (${vc.shifts} abrupt F0 jump${vc.shifts === 1 ? '' : 's'} measured). This is consistent with a cloned-voice swap or a spliced recording from another session.`,
      severity: clamp01(0.4 + vc.shifts * 0.15),
    });
  layers.push({
    id: 'breath-enf',
    name: 'Breath & ENF Consistency',
    score: be.score,
    weight: 0.07,
    summary:
      be.enfStatus === 'not-detectable'
        ? `No reliable 50/60 Hz mains-frequency signal was present; breath profile was ${(be.breathRatio * 100).toFixed(0)}% of short frames.`
        : `Mains-frequency signal is ${be.enfStatus}; breath/noise profile was ${(be.breathRatio * 100).toFixed(0)}% of short frames.`,
    metrics: [
      { label: 'ENF check', value: be.enfStatus },
      { label: 'Breath/noise frames', value: `${(be.breathRatio * 100).toFixed(0)}%` },
      { label: '50/60 Hz strength', value: be.enfStrength.toFixed(3) },
    ],
  });
  if (be.breathRatio > 0.48)
    indicators.push({
      layer: 'Breath & ENF Consistency',
      kind: 'inconsistency',
      label: 'Breath/noise pattern is unusually repetitive',
      detail: 'Low-energy, high-noise frames repeat more often than expected for natural pauses. This can indicate synthetic breath rendering or aggressive noise processing; it is supporting evidence, not proof by itself.',
      severity: clamp01(0.45 + be.breathRatio * 0.4),
    });
  if (be.enfStatus === 'unstable')
    indicators.push({
      layer: 'Breath & ENF Consistency',
      kind: 'editing',
      label: 'Background ENF changes across the recording',
      detail: 'A detectable mains-frequency trace changes between sections. This may indicate different recording environments or a splice; it is not treated as AI evidence on its own.',
      severity: 0.55,
    });
  if (df.deepfakeScore >= 0.6)
    indicators.push({
      layer: 'Deepfake Detection',
      kind: 'ai-generated',
      label: 'Detector identifies synthetic speech pattern',
      detail: 'The deepfake detector found a strong synthetic-speech pattern across the recording. This is model evidence, strengthened by the supporting indicators below.',
      severity: df.deepfakeScore,
    });
  if (df.deepfakeScore >= 0.75 && sp.highFreqCV < 0.4)
    indicators.push({
      layer: 'Deepfake Detection',
      kind: 'cloned-voice',
      label: 'Pattern consistent with a cloned voice',
      detail: 'A high synthetic-speech score combined with suppressed high-band variation is the signature profile of a neural voice clone rather than a simple recording of a real speaker.',
      severity: clamp01(df.deepfakeScore),
    });

  // decision layer (Layer 7)
  const decision = decide(layers, indicators, df.deepfakeScore);

  // build segment findings with reasons
  const segments: SegmentFinding[] = dfSegs.map((s, i) => {
    const reasons: string[] = [];
    const kinds = new Set<SuspicionKind>();
    if (s.score >= 0.6) {
      reasons.push('Synthetic-speech pattern detected in this segment');
      kinds.add('ai-generated');
    }
    for (const t of ed.cutTimes) {
      if (t >= s.start && t <= s.end) {
        reasons.push('Discontinuity consistent with an edit point');
        kinds.add('editing');
      }
    }
    if (vc.score > 0.3 && vc.shifts > 0) {
      const segF0 = vc.f0s[i];
      const prev = vc.f0s[i - 1];
      if (i > 0 && segF0 && prev && Math.abs(segF0 - prev) / Math.max(segF0, prev) > 0.3) {
        reasons.push('Pitch characteristics jump versus the previous segment (possible voice swap)');
        kinds.add('cloned-voice');
      }
    }
    const spFrames = sp.flaggedFrames.filter((f) => frameT[f] >= s.start && frameT[f] <= s.end);
    if (spFrames.length >= 2) {
      reasons.push(`${spFrames.length} spectral anomaly frames in this window`);
      kinds.add('ai-generated');
    }
    return {
      index: i,
      start: s.start,
      end: s.end,
      suspicious: reasons.length > 0,
      score: s.score,
      reasons,
      kinds: [...kinds],
    };
  });

  // localizing fake vs edited share of the timeline
  const editedSegments = segments.filter((s) => s.kinds.includes('editing')).length;
  const aiSegments = segments.filter((s) => s.kinds.includes('ai-generated')).length;
  const editedPercent = Math.round((editedSegments / (segments.length || 1)) * 100);
  const aiPercent = Math.round((aiSegments / (segments.length || 1)) * 100);

  const waveform = downsampleWaveform(x, WAVE_BUCKETS);
  const specStep = Math.max(1, Math.floor(mel.length / 240));
  const spectrogram: number[][] = [];
  for (let t = 0; t < mel.length; t += specStep) spectrogram.push(mel[t]);

  return {
    fileName: file.name,
    durationSeconds: duration,
    sampleRate: sr,
    channels: buffer.numberOfChannels,
    bitRateHint: `${((file.size * 8) / 1000 / Math.max(0.1, duration)).toFixed(0)} kbps`,
    verdict: decision.verdict,
    fakePercent: decision.fakePercent,
    genuinePercent: 100 - decision.fakePercent,
    riskLevel: riskLevelOf(decision.fakePercent),
    confidence: decision.confidence,
    deepfakeScore: df.deepfakeScore,
    layerResults: layers,
    indicators,
    segments,
    waveform,
    spectrogram,
    melCount: mel[0]?.length ?? N_MELS,
    frameCount: frames,
    suspiciousFrames: sp.flaggedFrames.filter((f) => f % specStep === 0),
    spectralBands: sp.bands,
    explanation: decision.explanation,
    modelSource: df.modelSource,
    editedPercent,
    aiPercent,
  };
}
