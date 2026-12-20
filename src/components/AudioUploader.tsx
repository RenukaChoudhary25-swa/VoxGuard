import { useEffect, useRef, useState, useCallback } from 'react';
import { Mic, Play, Pause, Upload } from 'lucide-react';
import type { AnalysisResult } from '@/lib/types';

interface Props {
  file: File | null;
  result: AnalysisResult | null;
  audioUrl: string | null;
  onFileSelected: (file: File | null) => void;
  acceptRecordings: boolean;
}

function fmt(t: number): string {
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

const ACCEPTED = '.wav,.mp3,.m4a,.flac,.ogg,.opus,audio/*';

export function kindColor(kind: string): string {
  switch (kind) {
    case 'editing':
      return '#b45309';
    case 'compression':
      return '#0369a1';
    case 'inconsistency':
      return '#0f766e';
    default:
      return '#dc2626';
  }
}

export default function AudioUploader({ file, result, audioUrl, onFileSelected, acceptRecordings }: Props) {
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [dragOver, setDragOver] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recordingTime, setRecordingTime] = useState(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    const onTime = () => setCurrentTime(audio.currentTime);
    const onEnd = () => setPlaying(false);
    const onMeta = () => setDuration(audio.duration || 0);
    audio.addEventListener('timeupdate', onTime);
    audio.addEventListener('ended', onEnd);
    audio.addEventListener('loadedmetadata', onMeta);
    return () => {
      audio.removeEventListener('timeupdate', onTime);
      audio.removeEventListener('ended', onEnd);
      audio.removeEventListener('loadedmetadata', onMeta);
    };
  }, [audioUrl]);

  const togglePlay = useCallback(() => {
    const audio = audioRef.current;
    if (!audio) return;
    if (playing) {
      audio.pause();
      setPlaying(false);
    } else {
      audio.play();
      setPlaying(true);
    }
  }, [playing]);

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      chunksRef.current = [];
      rec.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      rec.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: rec.mimeType || 'audio/webm' });
        const ext = (rec.mimeType || 'audio/webm').includes('ogg') ? 'ogg' : 'webm';
        const f = new File([blob], `microphone-recording-${Date.now()}.${ext}`, { type: blob.type });
        onFileSelected(f);
      };
      rec.start();
      recorderRef.current = rec;
      setRecording(true);
      setRecordingTime(0);
      timerRef.current = window.setInterval(() => setRecordingTime((t) => t + 1), 1000);
    } catch {
      alert('Microphone access was denied. Allow microphone permission to record directly.');
    }
  };

  const stopRecording = () => {
    recorderRef.current?.stop();
    recorderRef.current = null;
    setRecording(false);
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  const totalTime = duration || result?.durationSeconds || 0;
  const progress = totalTime ? currentTime / totalTime : 0;

  const suspiciousRange = (t: number): string | null => {
    if (!result) return null;
    for (const s of result.segments) {
      if (t >= s.start && t <= s.end && s.suspicious) {
        return s.kinds[0] || 'ai-generated';
      }
    }
    return null;
  };

  return (
    <div className="space-y-4">
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED}
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onFileSelected(f);
          e.target.value = '';
        }}
      />

      {!file && (
        <div
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            const f = e.dataTransfer.files?.[0];
            if (f) onFileSelected(f);
          }}
          className={`cursor-pointer rounded-2xl border-2 border-dashed bg-white px-6 py-14 text-center transition-all duration-200 ${
            dragOver
              ? 'border-sky-500 bg-sky-50 scale-[1.01]'
              : 'border-sky-200 hover:border-sky-400 hover:bg-sky-50/50'
          }`}
        >
          <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-full bg-sky-100">
            <Upload className="h-6 w-6 text-sky-600" />
          </div>
          <p className="text-lg font-medium text-gray-800">Drop an audio file here, or click to browse</p>
          <p className="mt-1 text-sm text-gray-500">WAV, MP3, M4A, FLAC, OGG and OPUS are supported — any recording works</p>
        </div>
      )}

      {acceptRecordings && (
        <button
          onClick={recording ? stopRecording : startRecording}
          className={`flex w-full items-center justify-center gap-2 rounded-xl px-5 py-3 font-medium transition-all duration-200 ${
            recording
              ? 'bg-red-600 text-white hover:bg-red-700'
              : 'bg-sky-600 text-white shadow-sm shadow-sky-200 hover:bg-sky-700 hover:shadow-md'
          }`}
        >
          {recording ? (
            <>
              <span className="flex h-3 w-3">
                <span className="absolute inline-flex h-3 w-3 animate-ping rounded-full bg-red-300 opacity-75" />
                <span className="relative inline-flex h-3 w-3 rounded-full bg-white" />
              </span>
              Stop recording ({fmt(recordingTime)})
            </>
          ) : (
            <>
              <Mic className="h-4 w-4" />
              Record with microphone instead
            </>
          )}
        </button>
      )}

      {file && audioUrl && (
        <div className="rounded-2xl border border-gray-200 bg-white p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0">
              <p className="truncate font-medium text-gray-900">{file.name}</p>
              <p className="text-sm text-gray-500">
                {(file.size / 1024).toFixed(0)} kB · {result ? `${result.sampleRate} Hz · ${result.channels} ch · ${result.bitRateHint}` : 'loaded'}
              </p>
            </div>
            <button
              onClick={() => {
                onFileSelected(null);
              }}
              className="rounded-lg border border-gray-200 px-3 py-1.5 text-sm text-gray-600 transition-colors hover:border-sky-300 hover:bg-sky-50 hover:text-sky-700"
            >
              Choose another file
            </button>
          </div>

          <div className="mt-4 flex items-center gap-4">
            <button
              onClick={togglePlay}
              className="flex h-11 w-11 flex-shrink-0 items-center justify-center rounded-full bg-sky-600 text-white shadow-sm shadow-sky-200 transition-all duration-200 hover:bg-sky-700 hover:scale-105"
              aria-label={playing ? 'Pause' : 'Play'}
            >
              {playing ? <Pause className="h-5 w-5" /> : <Play className="ml-0.5 h-5 w-5" />}
            </button>
            <div className="flex-1">
              {result ? (
                <WaveformCanvas result={result} progress={progress} />
              ) : (
                <div className="h-10 w-full animate-pulse rounded-lg bg-sky-50" />
              )}
            </div>
          </div>
          <div className="mt-1 flex justify-between text-xs tabular-nums text-gray-500">
            <span>{fmt(currentTime)}</span>
            <span>{fmt(totalTime)}</span>
          </div>
          <audio ref={audioRef} src={audioUrl} preload="metadata" className="hidden" />
        </div>
      )}
    </div>
  );
}

export function WaveformCanvas({ result, progress }: { result: AnalysisResult; progress: number }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;
    const dpr = window.devicePixelRatio || 1;
    const w = parent.clientWidth;
    const h = 40;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    const g = canvas.getContext('2d');
    if (!g) return;
    g.scale(dpr, dpr);
    g.clearRect(0, 0, w, h);

    const n = result.waveform.length;
    const barW = w / n;
    for (let i = 0; i < n; i++) {
      const t = (i / n) * result.durationSeconds;
      const kind = suspiciousRange(t, result);
      const played = i / n <= progress;
      let color = '#cbd5e1';
      if (kind) color = played ? kindColor(kind) : `${kindColor(kind)}66`;
      else if (played) color = '#0284c7';
      const amp = Math.max(0.04, result.waveform[i]);
      const bh = amp * h;
      g.fillStyle = color;
      g.fillRect(i * barW, (h - bh) / 2, Math.max(1, barW * 0.7), bh);
    }
  }, [result, progress]);

  return <canvas ref={canvasRef} className="block" />;
}

function suspiciousRange(t: number, result: AnalysisResult): string | null {
  for (const s of result.segments) {
    if (t >= s.start && t <= s.end && s.suspicious) return s.kinds[0] || 'ai-generated';
  }
  return null;
}
