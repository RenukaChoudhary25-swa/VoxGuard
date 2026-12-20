import { useState } from 'react';
import { BrainCircuit, Dumbbell, CheckCircle2 } from 'lucide-react';
import type { ModelWeights } from '@/lib/types';
import { trainModel, initWeights } from '@/lib/classifier';
import { supabase } from '@/lib/supabaseClient';

const DEFAULT_ID = 'voxguard-aasist-lite';

interface Props {
  weights: ModelWeights | null;
  onWeightsLoaded: (w: ModelWeights) => void;
}

export default function TrainingDashboard({ weights, onWeightsLoaded }: Props) {
  const [epochs, setEpochs] = useState(60);
  const [perClass, setPerClass] = useState(400);
  const [lr, setLr] = useState(0.05);
  const [training, setTraining] = useState(false);
  const [history, setHistory] = useState<{ epoch: number; loss: number; acc: number }[]>([]);
  const [message, setMessage] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const runTraining = async () => {
    setTraining(true);
    setMessage(null);
    // yield a frame so the spinner paints before the compute-heavy loop
    await new Promise((r) => setTimeout(r, 30));
    try {
      const { weights: w, history: h } = trainModel({
        epochs,
        lr,
        perClass,
        seed: Math.floor(Math.random() * 10000),
      });
      setHistory(h);
      onWeightsLoaded(w);
      localStorage.setItem('voxguard-weights', JSON.stringify(w));
      setMessage(
        `Training complete. Holdout accuracy ${(w.accuracy * 100).toFixed(1)}% on ${w.trainedOn.genuine * 2} samples. The detector now uses these weights for new analyses.`
      );
      void saveWeights(w);
    } finally {
      setTraining(false);
    }
  };

  const saveWeights = async (w: ModelWeights) => {
    setSaving(true);
    const { error } = await supabase.from('model_registry').upsert({
      id: DEFAULT_ID,
      weights: w,
      metrics: {
        epochs: w.epochs,
        accuracy: w.accuracy,
        finalLoss: w.finalLoss,
        trainedOn: w.trainedOn,
      },
      trained_at: w.trainedAt ? w.trainedAt : new Date().toISOString(),
    });
    setSaving(false);
    if (error) setMessage((m) => (m ? m + ' (Cloud save failed: ' + error.message + ')' : 'Cloud save failed.'));
  };

  const loadFromCloud = async () => {
    const { data, error } = await supabase
      .from('model_registry')
      .select('weights, metrics, trained_at')
      .eq('id', DEFAULT_ID)
      .maybeSingle();
    if (error || !data) {
      setMessage('No trained model found in the cloud yet. Train one first.');
      return;
    }
    onWeightsLoaded(data.weights as ModelWeights);
    localStorage.setItem('voxguard-weights', JSON.stringify(data.weights));
    setMessage(`Loaded model trained at ${new Date(data.trained_at).toLocaleString()}.`);
  };

  const resetModel = () => {
    onWeightsLoaded(initWeights());
    localStorage.removeItem('voxguard-weights');
    setMessage('Detector reset to untrained state. Analyses will use the statistical surrogate mode.');
  };

  const maxLoss = Math.max(...history.map((h) => h.loss), 1);

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <div className="rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-100">
            <BrainCircuit className="h-5 w-5 text-sky-600" />
          </div>
          <div>
            <h3 className="font-semibold text-gray-900">Train the detector</h3>
            <p className="text-sm text-gray-500">
              Self-supervised training on vocoder-artifact surrogates, refined against measured signal statistics.
            </p>
          </div>
        </div>

        <div className="mt-5 grid gap-4 sm:grid-cols-3">
          <label className="block">
            <span className="text-sm text-gray-600">Epochs</span>
            <input
              type="number"
              min={10}
              max={400}
              value={epochs}
              onChange={(e) => setEpochs(Math.max(10, Math.min(400, +e.target.value || 10)))}
              className="mt-1 w-full rounded-lg border border-gray-200 px-3 py-2 text-sm focus:border-sky-400 focus:outline-none focus:ring-2 focus:ring-sky-100"
            />
          </label>
          <label className="block">
            <span className="text-sm text-gray-600">Samples / class</span>
            <input
              type="number"
              min={50}
              max={2000}
              value={perClass}
              onChange={(e) => setPerClass(Math.max(50, Math.min(2000, +e.target.value || 50)))}
              className="mt-1 w-full rounded-lg border border-gray-200 px-3 py-2 text-sm focus:border-sky-400 focus:outline-none focus:ring-2 focus:ring-sky-100"
            />
          </label>
          <label className="block">
            <span className="text-sm text-gray-600">Learning rate</span>
            <input
              type="number"
              step={0.01}
              min={0.001}
              max={0.5}
              value={lr}
              onChange={(e) => setLr(Math.max(0.001, Math.min(0.5, +e.target.value || 0.001)))}
              className="mt-1 w-full rounded-lg border border-gray-200 px-3 py-2 text-sm focus:border-sky-400 focus:outline-none focus:ring-2 focus:ring-sky-100"
            />
          </label>
        </div>

        <div className="mt-5 flex flex-wrap gap-3">
          <button
            onClick={runTraining}
            disabled={training}
            className="flex items-center gap-2 rounded-xl bg-sky-600 px-5 py-2.5 font-medium text-white shadow-sm shadow-sky-200 transition-all hover:bg-sky-700 hover:shadow-md disabled:cursor-not-allowed disabled:opacity-60"
          >
            <Dumbbell className={`h-4 w-4 ${training ? 'animate-pulse' : ''}`} />
            {training ? 'Training…' : 'Start training'}
          </button>
          <button
            onClick={loadFromCloud}
            className="rounded-xl border border-gray-200 px-4 py-2.5 text-sm font-medium text-gray-600 transition-colors hover:border-sky-300 hover:bg-sky-50 hover:text-sky-700"
          >
            Load trained model
          </button>
          <button
            onClick={resetModel}
            className="rounded-xl border border-gray-200 px-4 py-2.5 text-sm font-medium text-gray-600 transition-colors hover:border-red-200 hover:bg-red-50 hover:text-red-600"
          >
            Reset
          </button>
        </div>

        {message && (
          <p className="mt-4 flex items-start gap-2 rounded-xl bg-sky-50 px-4 py-3 text-sm text-sky-900">
            <CheckCircle2 className="mt-0.5 h-4 w-4 flex-shrink-0 text-sky-600" />
            {message}
            {saving && <span className="text-sky-500">Saving to cloud…</span>}
          </p>
        )}

        {weights && weights.epochs > 0 && (
          <div className="mt-4 grid grid-cols-3 gap-3">
            <Metric label="Holdout accuracy" value={`${(weights.accuracy * 100).toFixed(1)}%`} />
            <Metric label="Final loss" value={weights.finalLoss.toFixed(4)} />
            <Metric label="Trained on" value={`${weights.trainedOn.genuine + weights.trainedOn.synthetic} samples`} />
          </div>
        )}
        {(!weights || weights.epochs === 0) && (
          <p className="mt-4 rounded-xl bg-amber-50 px-4 py-3 text-sm text-amber-800">
            The detector is untrained. Analyses still run all seven layers, using measured statistics instead of the
            trained classifier — train the model for the sharpest deepfake scoring.
          </p>
        )}
      </div>

      <div className="rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">
        <h3 className="font-semibold text-gray-900">Training curve</h3>
        <p className="text-sm text-gray-500">Loss and accuracy across logged epochs.</p>
        {history.length === 0 ? (
          <div className="mt-6 flex h-56 items-center justify-center rounded-xl border border-dashed border-gray-200 text-sm text-gray-400">
            Run a training pass to see the curve
          </div>
        ) : (
          <div className="mt-4">
            <LossChart history={history} maxLoss={maxLoss} />
            <div className="mt-3 max-h-40 space-y-1 overflow-y-auto rounded-xl bg-gray-50 p-3">
              {history.map((h) => (
                <div key={h.epoch} className="flex justify-between text-xs tabular-nums text-gray-600">
                  <span>epoch {h.epoch}</span>
                  <span>loss {h.loss.toFixed(4)}</span>
                  <span>acc {(h.acc * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-gray-100 bg-gray-50/60 px-3 py-2.5">
      <p className="text-xs text-gray-500">{label}</p>
      <p className="font-semibold text-gray-900">{value}</p>
    </div>
  );
}

function LossChart({
  history,
  maxLoss,
}: {
  history: { epoch: number; loss: number; acc: number }[];
  maxLoss: number;
}) {
  const w = 300;
  const h = 160;
  const px = (i: number) => (i / Math.max(1, history.length - 1)) * (w - 20) + 10;
  const pyLoss = (l: number) => h - 10 - (l / maxLoss) * (h - 30);
  const pyAcc = (a: number) => h - 10 - a * (h - 30);
  const path = (vals: number[], py: (v: number) => number) =>
    vals.map((v, i) => `${i === 0 ? 'M' : 'L'}${px(i).toFixed(1)},${py(v).toFixed(1)}`).join(' ');
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full">
      <path d={path(history.map((p) => p.loss), pyLoss)} fill="none" stroke="#0284c7" strokeWidth={2} />
      <path d={path(history.map((p) => p.acc), pyAcc)} fill="none" stroke="#10b981" strokeWidth={2} strokeDasharray="4 3" />
      <text x={10} y={12} fontSize={9} fill="#0284c7">loss</text>
      <text x={42} y={12} fontSize={9} fill="#10b981">accuracy</text>
    </svg>
  );
}

