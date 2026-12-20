import { useEffect, useRef } from 'react';
import type { AnalysisResult } from '@/lib/types';
import { kindColor } from './AudioUploader';

export default function SpectrogramView({
  result,
  progress,
  onSeek,
}: {
  result: AnalysisResult;
  progress: number;
  onSeek: (t: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;
    const dpr = window.devicePixelRatio || 1;
    const w = parent.clientWidth;
    const h = 180;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    const g = canvas.getContext('2d');
    if (!g) return;
    g.scale(dpr, dpr);

    const frames = result.spectrogram.length;
    if (!frames) return;
    const bins = result.spectrogram[0].length;
    const cellW = w / frames;
    const cellH = h / bins;
    for (let f = 0; f < frames; f++) {
      for (let b = 0; b < bins; b++) {
        const v = result.spectrogram[f][bins - 1 - b];
        // light-blue spectrogram palette (perceptual-ish, theme-matched)
        const t = Math.min(1, Math.max(0, v));
        const r = Math.round(255 * (1 - t) + 12 * t);
        const gg = Math.round(255 * (1 - t) + 74 * t * t + 140 * t * (1 - t));
        const bl = Math.round(255 * (1 - t) + 180 * t);
        g.fillStyle = `rgb(${r},${gg},${bl})`;
        g.fillRect(f * cellW, b * cellH, cellW + 0.5, cellH + 0.5);
      }
    }

    // suspicious frame overlays
    g.globalAlpha = 0.28;
    g.fillStyle = '#dc2626';
    for (const fi of result.suspiciousFrames) {
      if (fi < frames) g.fillRect(fi * cellW, 0, Math.max(2, cellW), h);
    }
    g.globalAlpha = 1;

    // edit markers
    for (const s of result.segments) {
      if (!s.kinds.includes('editing')) continue;
      const x = (s.start / result.durationSeconds) * w;
      g.fillStyle = '#b45309';
      g.fillRect(x - 1, 0, 2, h);
    }

    // playhead
    const px = progress * w;
    g.fillStyle = '#0f172a';
    g.fillRect(px - 0.5, 0, 1, h);
  }, [result, progress]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const rel = (e.clientX - rect.left) / rect.width;
    onSeek(Math.max(0, Math.min(1, rel)) * result.durationSeconds);
  };

  return (
    <div>
      <canvas
        ref={canvasRef}
        onClick={handleClick}
        className="block w-full cursor-crosshair rounded-lg"
      />
      <div className="mt-2 flex flex-wrap items-center gap-4 text-xs text-gray-500">
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-red-600/70" /> flagged spectral anomaly
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-amber-700" /> edit point
        </span>
        <span className="ml-auto">click the spectrogram to seek</span>
      </div>
    </div>
  );
}
