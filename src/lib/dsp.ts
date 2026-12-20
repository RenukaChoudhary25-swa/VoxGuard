// Real-time DSP: decoding, resampling, FFT, mel spectrogram, acoustic features.

export const TARGET_SR = 16000;
export const N_FFT = 512;
export const N_MELS = 64;
export const HOP = 256;

let sharedCtx: AudioContext | null = null;
function ctx(): AudioContext {
  if (!sharedCtx) sharedCtx = new AudioContext();
  return sharedCtx;
}

export async function decodeAudioFile(file: File | Blob): Promise<AudioBuffer> {
  const data = await file.arrayBuffer();
  return ctx().decodeAudioData(data);
}

export function toMono(buffer: AudioBuffer): Float32Array {
  const { numberOfChannels, length } = buffer;
  if (numberOfChannels === 1) return buffer.getChannelData(0).slice();
  const out = new Float32Array(length);
  for (let c = 0; c < numberOfChannels; c++) {
    const ch = buffer.getChannelData(c);
    for (let i = 0; i < length; i++) out[i] += ch[i] / numberOfChannels;
  }
  return out;
}

export function resample(
  data: Float32Array,
  fromSr: number,
  toSr: number
): Float32Array {
  if (fromSr === toSr) return data;
  const ratio = toSr / fromSr;
  const outLen = Math.max(1, Math.floor(data.length * ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i / ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(data.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = data[i0] * (1 - frac) + data[i1] * frac;
  }
  return out;
}

export function normalize(data: Float32Array): Float32Array {
  let peak = 0;
  for (let i = 0; i < data.length; i++) {
    const a = Math.abs(data[i]);
    if (a > peak) peak = a;
  }
  if (peak === 0 || peak > 0.98) return data;
  const g = 0.95 / peak;
  const out = new Float32Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = data[i] * g;
  return out;
}

// Hann-windowed FFT (radix-2 Cooley-Tukey)
function fft(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ur = re[i + k];
        const ui = im[i + k];
        const vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
        const vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
        re[i + k] = ur + vr;
        im[i + k] = ui + vi;
        re[i + k + len / 2] = ur - vr;
        im[i + k + len / 2] = ui - vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}

function hann(n: number): Float32Array {
  const w = new Float32Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
  return w;
}

export function stftMagnitude(x: Float32Array): Float32Array[] {
  const win = hann(N_FFT);
  const frames: Float32Array[] = [];
  const re = new Float32Array(N_FFT);
  const im = new Float32Array(N_FFT);
  const half = N_FFT / 2;
  for (let start = 0; start + N_FFT <= x.length; start += HOP) {
    for (let i = 0; i < N_FFT; i++) {
      re[i] = x[start + i] * win[i];
      im[i] = 0;
    }
    fft(re, im);
    const mag = new Float32Array(half);
    for (let k = 0; k < half; k++) mag[k] = Math.hypot(re[k], im[k]);
    frames.push(mag);
  }
  return frames;
}

export function hzToMel(hz: number): number {
  return 1125 * Math.log(1 + hz / 700);
}
export function melToHz(m: number): number {
  return 700 * (Math.exp(m / 1125) - 1);
}

export function melFilterbank(sr: number): Float32Array[] {
  const nBins = N_FFT / 2;
  const fMin = 20;
  const fMax = sr / 2;
  const mMin = hzToMel(fMin);
  const mMax = hzToMel(fMax);
  const points: number[] = [];
  for (let i = 0; i < N_MELS + 2; i++) {
    points.push(Math.floor(((nBins * melToHz(mMin + ((mMax - mMin) * i) / (N_MELS + 1))) / fMax)));
  }
  const bank: Float32Array[] = [];
  for (let m = 1; m <= N_MELS; m++) {
    const f = new Float32Array(nBins);
    const left = points[m - 1];
    const center = points[m];
    const right = points[m + 1];
    for (let k = left; k < right; k++) {
      if (k < center) f[k] = center === left ? 0 : (k - left) / (center - left);
      else f[k] = right === center ? 0 : (right - k) / (right - center);
    }
    bank.push(f);
  }
  return bank;
}

// log-mel spectrogram: frames x N_MELS, dB-normalized to 0..1
export function logMelSpectrogram(
  x: Float32Array,
  sr: number
): { mel: number[][]; frames: number } {
  const mags = stftMagnitude(x);
  const bank = melFilterbank(sr);
  const mel: number[][] = mags.map((mag) => {
    const row: number[] = [];
    for (let m = 0; m < N_MELS; m++) {
      let sum = 0;
      const f = bank[m];
      for (let k = 0; k < f.length; k++) sum += f[k] * mag[k];
      row.push(Math.log(sum + 1e-8));
    }
    return row;
  });
  // normalize to 0..1
  let min = Infinity;
  let max = -Infinity;
  for (const row of mel)
    for (const v of row) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
  const range = max - min || 1;
  for (const row of mel)
    for (let i = 0; i < row.length; i++) row[i] = (row[i] - min) / range;
  return { mel, frames: mags.length };
}

export function frameTimes(xLength: number, sr: number): number[] {
  const times: number[] = [];
  for (let start = 0; start + N_FFT <= xLength; start += HOP) {
    times.push((start + N_FFT / 2) / sr);
  }
  return times;
}

// ---------- Statistical features used by the detector ----------

// 4th-order spectral profile of a magnitude frame's energy distribution
export function spectralStats(mag: Float32Array, sr: number) {
  let sum = 0;
  for (let k = 0; k < mag.length; k++) sum += mag[k];
  const mean = sum / mag.length || 1e-10;
  let cent = 0;
  for (let k = 0; k < mag.length; k++) cent += (k * sr / N_FFT) * mag[k];
  cent /= mean * mag.length;
  let m2 = 0, m3 = 0, m4 = 0;
  for (let k = 0; k < mag.length; k++) {
    const f = (k * sr) / N_FFT;
    const d = f - cent;
    const p = mag[k] / (mean * mag.length);
    m2 += d * d * p;
    m3 += d * d * d * p;
    m4 += d * d * d * d * p;
  }
  const std = Math.sqrt(m2) || 1e-10;
  return {
    centroid: cent,
    spread: std,
    skew: m3 / (std ** 3),
    kurtosis: m4 / (std ** 4),
  };
}

export function zcr(x: Float32Array): number {
  let z = 0;
  for (let i = 1; i < x.length; i++) {
    if ((x[i - 1] >= 0) !== (x[i] >= 0)) z++;
  }
  return z / x.length;
}

export function rms(x: Float32Array): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return Math.sqrt(s / (x.length || 1));
}

export function kurtosis(x: Float32Array): number {
  const n = x.length || 1;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let m2 = 0, m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    m2 += d * d;
    m4 += d * d * d * d;
  }
  m2 /= n;
  m4 /= n;
  return m4 / ((m2 * m2) || 1e-20);
}

// Autocorrelation-based pitch (F0) estimate, 70-400 Hz
export function pitch(x: Float32Array, sr: number): number {
  const minLag = Math.floor(sr / 400);
  const maxLag = Math.floor(sr / 70);
  if (x.length < maxLag + 1) return 0;
  let bestLag = 0;
  let bestVal = 0;
  for (let lag = minLag; lag <= maxLag && lag < x.length; lag++) {
    let s = 0;
    for (let i = 0; i < x.length - lag; i++) s += x[i] * x[i + lag];
    if (s > bestVal) {
      bestVal = s;
      bestLag = lag;
    }
  }
  if (bestLag === 0) return 0;
  const norm = bestVal / (x.length - bestLag);
  const energy = rms(x);
  if (norm < energy * 0.5) return 0; // unvoiced
  return sr / bestLag;
}

// Group of cepstral coefficients via log-mel DCT (prosody/pitch proxy features)
export function dctCeps(melFrame: number[], count: number): number[] {
  const out: number[] = [];
  const M = melFrame.length;
  for (let j = 0; j < count; j++) {
    let s = 0;
    for (let i = 0; i < M; i++) s += melFrame[i] * Math.cos((Math.PI * j * (i + 0.5)) / M);
    out.push(s / M);
  }
  return out;
}

export function downsampleWaveform(x: Float32Array, buckets: number): number[] {
  const out: number[] = [];
  const size = Math.max(1, Math.floor(x.length / buckets));
  for (let b = 0; b < buckets; b++) {
    let peak = 0;
    const start = b * size;
    const end = Math.min(x.length, start + size);
    for (let i = start; i < end; i++) {
      const a = Math.abs(x[i]);
      if (a > peak) peak = a;
    }
    out.push(peak);
  }
  return out;
}
