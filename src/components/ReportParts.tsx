import { CheckCircle2, CircleAlert, ShieldAlert } from 'lucide-react';
import type { AnalysisResult } from '@/lib/types';
import { kindColor } from './AudioUploader';

export function VerdictCard({ result }: { result: AnalysisResult }) {
  const genuine = result.verdict === 'genuine';
  const spoof = result.verdict === 'spoof';
  const tone = genuine
    ? 'border-emerald-200 bg-emerald-50'
    : spoof
      ? 'border-red-200 bg-red-50'
      : 'border-amber-200 bg-amber-50';
  const icon = genuine ? (
    <CheckCircle2 className="h-8 w-8 text-emerald-600" />
  ) : spoof ? (
    <ShieldAlert className="h-8 w-8 text-red-600" />
  ) : (
    <CircleAlert className="h-8 w-8 text-amber-600" />
  );

  return (
    <div className={`rounded-2xl border p-6 shadow-sm ${tone}`}>
      <div className="flex flex-wrap items-start gap-4">
        <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-white shadow-sm">{icon}</div>
        <div className="min-w-0 flex-1">
          <p className={`text-sm font-semibold uppercase tracking-[0.16em] ${genuine ? 'text-emerald-700' : spoof ? 'text-red-700' : 'text-amber-700'}`}>
            {genuine ? 'Verified' : spoof ? 'Attention required' : 'Review recommended'}
          </p>
          <h2 className="mt-1 text-2xl font-semibold tracking-tight text-gray-900 sm:text-3xl">
            {genuine ? 'This recording is genuine' : spoof ? 'This recording may be fake' : 'This recording is inconclusive'}
          </h2>
          <p className="mt-1 text-sm text-gray-600">
            {result.fileName} · {result.durationSeconds.toFixed(1)}s · analysis confidence {(result.confidence * 100).toFixed(0)}%
          </p>
        </div>
        <span className={`rounded-full border bg-white px-3 py-1 text-sm font-medium ${genuine ? 'border-emerald-200 text-emerald-700' : spoof ? 'border-red-200 text-red-700' : 'border-amber-200 text-amber-700'}`}>
          {genuine ? 'Verified genuine' : spoof ? 'Potential spoof' : 'Unverified'}
        </span>
      </div>

      {genuine ? (
        <div className="mt-5 rounded-xl border border-emerald-200/80 bg-white/75 px-4 py-3 text-sm font-medium text-emerald-800">
          Verified genuine.
        </div>
      ) : (
        <div className="mt-5 rounded-xl border border-white/80 bg-white/70 px-4 py-3 text-sm leading-relaxed text-gray-700">
          {result.explanation[0]}
        </div>
      )}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-gray-100 bg-gray-50/60 px-4 py-3">
      <p className="text-xs text-gray-500">{label}</p>
      <p className="text-lg font-semibold text-gray-900">{value}</p>
    </div>
  );
}

export function LayerBreakdown({ result }: { result: AnalysisResult }) {
  return (
    <div className="rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">
      <h3 className="text-lg font-semibold text-gray-900">Detection layers</h3>
      <p className="mt-0.5 text-sm text-gray-500">Measured signals used to reach the result.</p>
      <div className="mt-4 space-y-4">
        {result.layerResults.map((layer) => (
          <div key={layer.id} className="rounded-xl border border-gray-100 p-4 transition-colors hover:border-sky-200">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="font-medium text-gray-900">{layer.name}</p>
              <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${layer.score > 0.5 ? 'bg-red-50 text-red-700' : layer.score > 0.25 ? 'bg-amber-50 text-amber-700' : 'bg-emerald-50 text-emerald-700'}`}>
                {layer.score > 0.5 ? 'irregular' : layer.score > 0.25 ? 'review' : 'within range'}
              </span>
            </div>
            <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-gray-100">
              <div
                className={`h-full rounded-full transition-all duration-700 ${layer.score > 0.5 ? 'bg-red-400' : layer.score > 0.25 ? 'bg-amber-400' : 'bg-emerald-400'}`}
                style={{ width: `${Math.max(3, layer.score * 100)}%` }}
              />
            </div>
            <p className="mt-2 text-sm text-gray-600">{layer.summary}</p>
            <div className="mt-2 flex flex-wrap gap-2">
              {layer.metrics.map((metric) => (
                <span key={metric.label} className="rounded-lg bg-sky-50 px-2.5 py-1 text-xs text-sky-800">
                  {metric.label}: <span className="font-medium">{metric.value}</span>
                </span>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export function IndicatorList({ result }: { result: AnalysisResult }) {
  if (result.verdict === 'genuine') return null;
  return (
    <div className="rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">
      <h3 className="text-lg font-semibold text-gray-900">Why this needs review</h3>
      <p className="mt-0.5 text-sm text-gray-500">Measured evidence, with the source layer and likely interpretation.</p>
      {result.indicators.length === 0 ? (
        <p className="mt-4 rounded-xl bg-amber-50 px-4 py-3 text-sm text-amber-800">
          The evidence is mixed, but no single indicator is strong enough to name a specific manipulation type.
        </p>
      ) : (
        <ul className="mt-4 space-y-3">
          {result.indicators.map((indicator, index) => (
            <li key={index} className="rounded-xl border border-gray-100 p-4">
              <div className="flex flex-wrap items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: kindColor(indicator.kind) }} />
                <p className="font-medium text-gray-900">{indicator.label}</p>
                <span className="ml-auto rounded-full bg-gray-50 px-2 py-0.5 text-xs text-gray-500">{indicator.layer}</span>
              </div>
              <p className="mt-1.5 text-sm leading-relaxed text-gray-600">{indicator.detail}</p>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function SegmentTimeline({ result }: { result: AnalysisResult }) {
  if (result.verdict === 'genuine') return null;
  return (
    <div className="rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">
      <h3 className="text-lg font-semibold text-gray-900">Where the irregularities were found</h3>
      <p className="mt-0.5 text-sm text-gray-500">AI, cloned-voice, editing, and background-consistency signals are separated below.</p>
      <div className="mt-4 space-y-2">
        {result.segments.map((segment) => (
          <div key={segment.index} className={`rounded-xl border p-3 transition-colors ${segment.suspicious ? 'border-red-100 bg-red-50/40 hover:border-red-200' : 'border-gray-100 hover:border-sky-200'}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="font-mono text-sm font-medium text-gray-900">{segment.start.toFixed(2)}s – {segment.end.toFixed(2)}s</p>
              <div className="flex items-center gap-2">
                {segment.kinds.map((kind) => (
                  <span key={kind} className="rounded-full px-2 py-0.5 text-xs font-medium" style={{ backgroundColor: `${kindColor(kind)}18`, color: kindColor(kind) }}>
                    {kind}
                  </span>
                ))}
                <span className={`text-xs font-medium ${segment.suspicious ? 'text-red-600' : 'text-emerald-600'}`}>
                  {segment.suspicious ? 'review' : 'clear'}
                </span>
              </div>
            </div>
            {segment.reasons.length > 0 && (
              <ul className="mt-1.5 list-inside list-disc text-sm text-gray-600">
                {segment.reasons.map((reason, index) => <li key={index}>{reason}</li>)}
              </ul>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

export function ResultStats({ result }: { result: AnalysisResult }) {
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
      <Stat label="Voice status" value={result.verdict === 'genuine' ? 'Verified' : 'Review'} />
      <Stat label="AI signal" value={result.aiPercent > 0 ? 'Found' : 'Not found'} />
      <Stat label="Edit signal" value={result.editedPercent > 0 ? 'Found' : 'Not found'} />
      <Stat label="Indicators" value={String(result.indicators.length)} />
    </div>
  );
}
