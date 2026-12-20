export type Verdict = 'genuine' | 'spoof' | 'inconclusive';

export type SuspicionKind =
  | 'ai-generated'
  | 'spoof'
  | 'cloned-voice'
  | 'editing'
  | 'compression'
  | 'inconsistency';

export interface Indicator {
  layer: string;
  kind: SuspicionKind;
  label: string;
  detail: string;
  severity: number; // 0..1
}

export interface SegmentFinding {
  index: number;
  start: number;
  end: number;
  suspicious: boolean;
  score: number; // 0..1 model spoof score for this segment
  reasons: string[];
  kinds: SuspicionKind[];
}

export interface LayerResult {
  id: string;
  name: string;
  score: number; // 0..1 suspicion contribution
  weight: number;
  summary: string;
  metrics: { label: string; value: string }[];
}

export interface ParameterPass {
  name: string;
  pass: boolean;
  detail: string;
}

export interface AnalysisResult {
  fileName: string;
  durationSeconds: number;
  sampleRate: number;
  channels: number;
  bitRateHint: string;
  verdict: Verdict;
  fakePercent: number; // 0..100, 0 when genuine
  genuinePercent: number;
  riskLevel: 'low' | 'moderate' | 'elevated' | 'high';
  confidence: number; // 0..1 decision-layer confidence
  parameterPasses: ParameterPass[];
  deepfakeScore: number; // 0..1
  layerResults: LayerResult[];
  indicators: Indicator[];
  segments: SegmentFinding[];
  waveform: number[]; // downsampled abs peaks for display
  spectrogram: number[][]; // frames x melBins, 0..1
  melCount: number;
  frameCount: number;
  suspiciousFrames: number[]; // frame indices flagged by editing/spectral layers
  spectralBands: { low: number; mid: number; high: number }; // energy shares
  explanation: string[];
  modelSource: 'trained' | 'untrained';
  editedPercent: number; // share of timeline flagged as edited
  aiPercent: number; // share of timeline flagged as AI/spoof
}

export interface SegmentFeatureWindow {
  start: number;
  end: number;
  feature: number[];
  score: number;
}

export interface ModelWeights {
  version: number;
  featureDim: number;
  hiddenDim: number;
  w1: number[]; // hiddenDim x featureDim (row-major)
  b1: number[];
  w2: number[]; // hiddenDim
  b2: number;
  trainedOn: { genuine: number; synthetic: number };
  epochs: number;
  finalLoss: number;
  accuracy: number;
  trainedAt: string;
}
