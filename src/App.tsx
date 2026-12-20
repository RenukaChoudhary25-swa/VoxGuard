import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  AudioLines,
  CheckCircle2,
  CircleHelp,
  Clock3,
  Download,
  FileAudio2,
  FlaskConical,
  History,
  Info,
  LayoutDashboard,
  ShieldCheck,
  UploadCloud,
} from 'lucide-react';
import AudioUploader from '@/components/AudioUploader';
import SpectrogramView from '@/components/SpectrogramView';
import TrainingDashboard from '@/components/TrainingDashboard';
import { IndicatorList, LayerBreakdown, ResultStats, SegmentTimeline, VerdictCard } from '@/components/ReportParts';
import { decodeAudioFile, normalize, resample, toMono, TARGET_SR } from '@/lib/dsp';
import { isUsableWeights, initWeights } from '@/lib/classifier';
import { runAnalysis } from '@/lib/layers';
import { generateReport } from '@/lib/pdfReport';
import { supabase } from '@/lib/supabaseClient';
import type { AnalysisResult, ModelWeights } from '@/lib/types';

type Tab = 'analyze' | 'train' | 'history';

type HistoryRow = {
  id: string;
  file_name: string;
  duration_seconds: number;
  verdict: string;
  fake_percent: number;
  created_at: string;
  result: AnalysisResult;
};

const detectionLayers = [
  ['01', 'Synthetic speech', 'Voice-generation artifacts'],
  ['02', 'Manipulation', 'Cuts, joins and transitions'],
  ['03', 'Speaker consistency', 'Pitch and timbre changes'],
  ['04', 'Breath & ENF', 'Background and pause patterns'],
  ['05', 'Spectral detail', 'Frequency irregularities'],
];

export default function App() {
  const [tab, setTab] = useState<Tab>('analyze');
  const [file, setFile] = useState<File | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [weights, setWeights] = useState<ModelWeights | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [progressLabel, setProgressLabel] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryRow[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [info, setInfo] = useState<string | null>(null);
  const audioElRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    const cached = localStorage.getItem('voxguard-weights');
    let initialWeights = initWeights();
    if (cached) {
      try {
        const parsed: unknown = JSON.parse(cached);
        if (isUsableWeights(parsed)) initialWeights = parsed;
      } catch {
        localStorage.removeItem('voxguard-weights');
      }
    }
    setWeights(initialWeights);
    void loadHistory();
  }, []);

  const loadHistory = async () => {
    setHistoryLoading(true);
    const { data, error: loadError } = await supabase
      .from('analyses')
      .select('id, file_name, duration_seconds, verdict, fake_percent, created_at, result')
      .order('created_at', { ascending: false })
      .limit(25);
    setHistoryLoading(false);
    if (!loadError && data) setHistory(data as HistoryRow[]);
  };

  const selectFile = useCallback(
    async (nextFile: File | null) => {
      if (!nextFile) {
        setFile(null);
        setAudioUrl(null);
        setResult(null);
        setError(null);
        return;
      }
      setFile(nextFile);
      setAudioUrl(URL.createObjectURL(nextFile));
      setResult(null);
      setError(null);
      setAnalyzing(true);
      try {
        setProgressLabel('Reading recording…');
        const buffer = await decodeAudioFile(nextFile);
        setProgressLabel('Preparing acoustic signal…');
        const mono = normalize(resample(toMono(buffer), buffer.sampleRate, TARGET_SR));
        setProgressLabel('Checking synthetic speech, edits, voice consistency and ENF…');
        await new Promise((resolve) => setTimeout(resolve, 30));
        const analysis = await runAnalysis(nextFile, buffer, mono, { weights });
        setResult(analysis);
        setProgressLabel('');
        const { error: saveError } = await supabase.from('analyses').insert({
          file_name: analysis.fileName,
          duration_seconds: analysis.durationSeconds,
          verdict: analysis.verdict,
          fake_percent: analysis.fakePercent,
          result: analysis,
        });
        if (!saveError) void loadHistory();
      } catch (reason) {
        setError(`This recording could not be analyzed. ${reason instanceof Error ? reason.message : 'The audio format may not be supported by this browser.'}`);
        setFile(null);
        setAudioUrl(null);
      } finally {
        setAnalyzing(false);
      }
    },
    [weights]
  );

  const openInfo = (message: string) => {
    setTab('analyze');
    setInfo(message);
  };

  const onSeek = (seconds: number) => {
    const audio = audioElRef.current ?? document.querySelector('audio');
    if (audio) audio.currentTime = seconds;
  };

  return (
    <div className="min-h-screen bg-[#f7fbff] font-sans text-slate-800">
      <div className="mx-auto flex min-h-screen max-w-[1500px]">
        <aside className="hidden w-64 flex-col border-r border-sky-100 bg-white px-5 py-7 lg:flex">
          <Brand />
          <nav className="mt-12 space-y-2">
            <SidebarButton active={tab === 'analyze' && !info} icon={<LayoutDashboard className="h-4 w-4" />} label="Home" onClick={() => { setTab('analyze'); setInfo(null); }} />
            <SidebarButton active={tab === 'analyze' && Boolean(file)} icon={<AudioLines className="h-4 w-4" />} label="Analyse audio" onClick={() => { setTab('analyze'); setInfo(null); }} />
            <SidebarButton active={tab === 'history'} icon={<History className="h-4 w-4" />} label="History" onClick={() => { setTab('history'); setInfo(null); }} />
            <SidebarButton active={Boolean(info?.startsWith('VoxGuard'))} icon={<Info className="h-4 w-4" />} label="About" onClick={() => openInfo('VoxGuard runs layered audio forensics in your browser. It reports measured evidence and uses an inconclusive state when the signal is not strong enough to verify.')} />
            <SidebarButton active={Boolean(info?.startsWith('For help'))} icon={<CircleHelp className="h-4 w-4" />} label="Help" onClick={() => openInfo('For help, upload a clear recording or use the microphone button. Genuine results show a green Verified state. Non-genuine results include the time range and evidence type that needs review.')} />
          </nav>
          <div className="mt-auto rounded-2xl border border-sky-100 bg-sky-50 p-4">
            <ShieldCheck className="h-6 w-6 text-sky-600" />
            <p className="mt-3 text-sm font-semibold text-slate-900">Verify before you trust</p>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">Deepfakes can sound natural. VoxGuard keeps uncertain recordings clearly marked.</p>
          </div>
        </aside>

        <main className="min-w-0 flex-1">
          <header className="border-b border-sky-100 bg-white/90 backdrop-blur lg:hidden">
            <div className="flex items-center justify-between px-4 py-3">
              <Brand compact />
              <div className="flex items-center gap-1 rounded-xl bg-sky-50 p-1">
                <MobileNav active={tab === 'analyze'} icon={<FileAudio2 className="h-4 w-4" />} onClick={() => setTab('analyze')} />
                <MobileNav active={tab === 'train'} icon={<FlaskConical className="h-4 w-4" />} onClick={() => setTab('train')} />
                <MobileNav active={tab === 'history'} icon={<History className="h-4 w-4" />} onClick={() => setTab('history')} />
              </div>
            </div>
          </header>

          <div className="px-4 py-5 sm:px-8 sm:py-8 xl:px-12">
            {tab === 'analyze' && (
              <div className="space-y-7">
                <section className="relative overflow-hidden rounded-[28px] border border-sky-100 bg-gradient-to-br from-white via-white to-sky-50 px-6 py-8 sm:px-10 sm:py-10">
                  <div className="relative z-10 max-w-2xl">
                    <span className="inline-flex items-center gap-2 rounded-full border border-sky-200 bg-white px-3 py-1 text-xs font-semibold uppercase tracking-[0.16em] text-sky-700">
                      <ShieldCheck className="h-3.5 w-3.5" /> audio authenticity checker
                    </span>
                    <h1 className="mt-4 text-3xl font-semibold tracking-tight text-slate-950 sm:text-5xl">Listen. Verify. Trust.</h1>
                    <p className="mt-3 max-w-xl text-base leading-relaxed text-slate-600 sm:text-lg">Detect synthetic speech, manipulation and speaker mismatch with clear, evidence-based findings.</p>
                    <div className="mt-6 flex items-center gap-2 text-sm font-medium text-sky-700"><CheckCircle2 className="h-4 w-4" /> Genuine recordings receive a green Verified mark</div>
                  </div>
                  <div className="pointer-events-none absolute -right-6 bottom-0 hidden h-full w-[43%] items-center justify-center md:flex" aria-hidden>
                    <div className="flex items-center gap-2 text-sky-400/80">{Array.from({ length: 18 }).map((_, index) => <span key={index} className="w-2 rounded-full bg-current" style={{ height: `${22 + Math.abs(Math.sin(index * 0.7)) * 92}px` }} />)}</div>
                    <div className="absolute right-24 flex h-28 w-28 items-center justify-center rounded-full border-8 border-sky-100 bg-white shadow-sm"><UploadCloud className="h-12 w-12 text-sky-600" /></div>
                  </div>
                </section>

                {info && <div className="rounded-xl border border-sky-200 bg-sky-50 px-4 py-3 text-sm leading-relaxed text-sky-900">{info}</div>}

                {!result && !analyzing && (
                  <section className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
                    <div className="rounded-2xl border border-sky-100 bg-white p-5 shadow-sm sm:p-7">
                      <div className="mb-5 flex items-center gap-3"><div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-100"><UploadCloud className="h-5 w-5 text-sky-600" /></div><div><h2 className="text-xl font-semibold text-slate-900">Upload audio file</h2><p className="text-sm text-slate-500">Any clear recording works</p></div></div>
                      <AudioUploader file={file} result={result} audioUrl={audioUrl} onFileSelected={selectFile} acceptRecordings />
                      <p className="mt-4 text-center text-xs text-slate-400">WAV, MP3, M4A, FLAC, OGG, OPUS, and microphone recordings</p>
                    </div>
                    <DetectionLayers />
                  </section>
                )}

                {analyzing && <AnalysisProgress label={progressLabel} />}
                {error && <div className="rounded-2xl border border-red-200 bg-red-50 px-5 py-4 text-sm text-red-700">{error}</div>}

                {result && !analyzing && (
                  <div className="space-y-6">
                    <AudioUploader file={file} result={result} audioUrl={audioUrl} onFileSelected={selectFile} acceptRecordings />
                    <VerdictCard result={result} />
                    <ResultStats result={result} />
                    {result.verdict === 'genuine' ? (
                      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
                        <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm"><h3 className="text-lg font-semibold text-slate-900">Verified result</h3><p className="mt-2 text-sm leading-relaxed text-slate-600">The recording passed VoxGuard’s synthetic speech, manipulation, spectral, voice consistency, and breath/ENF checks. No further explanation is needed for this verified result.</p></div>
                        <DetectionLayers compact />
                      </div>
                    ) : (
                      <>
                        <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
                          <div className="rounded-2xl border border-sky-100 bg-white p-6 shadow-sm"><h3 className="text-lg font-semibold text-slate-900">Flagged signal map</h3><p className="mt-1 text-sm text-slate-500">Red marks unusual spectral frames. Amber marks possible edit or background changes.</p><div className="mt-4"><SpectrogramView result={result} progress={0} onSeek={onSeek} /></div></div>
                          <EvidenceSummary result={result} />
                        </div>
                        <div className="grid gap-6 xl:grid-cols-2"><IndicatorList result={result} /><LayerBreakdown result={result} /></div>
                        <SegmentTimeline result={result} />
                      </>
                    )}
                    <div className="flex flex-wrap justify-center gap-3"><button onClick={() => generateReport(result)} className="flex items-center gap-2 rounded-xl bg-sky-600 px-6 py-3 font-medium text-white shadow-sm shadow-sky-200 transition-all hover:bg-sky-700 hover:shadow-md"><Download className="h-4 w-4" /> Download forensic report</button><button onClick={() => selectFile(null)} className="rounded-xl border border-sky-200 bg-white px-6 py-3 font-medium text-sky-700 transition-colors hover:bg-sky-50">Analyse another recording</button></div>
                  </div>
                )}
              </div>
            )}

            {tab === 'train' && weights !== null && <div className="space-y-6"><div className="rounded-2xl border border-sky-100 bg-white p-6 shadow-sm"><h2 className="text-xl font-semibold text-slate-900">Detector training</h2><p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-600">Train the local acoustic classifier on balanced genuine and synthetic signal examples. New analyses combine the trained model with conservative acoustic calibration so normal voices are not labelled fake from compression alone.</p></div><TrainingDashboard weights={weights} onWeightsLoaded={setWeights} /></div>}
            {tab === 'history' && <HistoryView history={history} loading={historyLoading} refresh={loadHistory} onView={(row) => { setResult(row.result); setFile(new File([], row.file_name)); setAudioUrl(null); setTab('analyze'); }} />}
          </div>
        </main>
      </div>
    </div>
  );
}

function Brand({ compact = false }: { compact?: boolean }) {
  return <div className="flex items-center gap-3"><div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-600"><ShieldCheck className="h-5 w-5 text-white" /></div><div><p className="font-semibold tracking-tight text-slate-950">VoxGuard</p>{!compact && <p className="text-xs text-slate-500">Listen. Verify. Trust.</p>}</div></div>;
}

function SidebarButton({ active, icon, label, onClick }: { active: boolean; icon: React.ReactNode; label: string; onClick: () => void }) {
  return <button onClick={onClick} className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left text-sm font-medium transition-colors ${active ? 'bg-sky-600 text-white shadow-sm shadow-sky-200' : 'text-slate-600 hover:bg-sky-50 hover:text-sky-700'}`}>{icon}{label}</button>;
}

function MobileNav({ active, icon, onClick }: { active: boolean; icon: React.ReactNode; onClick: () => void }) {
  return <button onClick={onClick} className={`rounded-lg p-2 ${active ? 'bg-white text-sky-700 shadow-sm' : 'text-slate-500'}`}>{icon}</button>;
}

function DetectionLayers({ compact = false }: { compact?: boolean }) {
  return <div className="rounded-2xl border border-sky-100 bg-white p-5 shadow-sm"><div className="flex items-center gap-2"><FlaskConical className="h-5 w-5 text-sky-600" /><h2 className="font-semibold text-slate-900">Detection layers</h2></div><div className={`mt-4 ${compact ? 'space-y-2' : 'space-y-3'}`}>{detectionLayers.map(([number, title, detail]) => <div key={number} className="flex items-start gap-3"><span className="flex h-7 w-7 flex-shrink-0 items-center justify-center rounded-lg bg-sky-50 text-xs font-semibold text-sky-700">{number}</span><div><p className="text-sm font-medium text-slate-800">{title}</p><p className="text-xs text-slate-500">{detail}</p></div></div>)}</div></div>;
}

function AnalysisProgress({ label }: { label: string }) {
  return <div className="flex items-center justify-center gap-3 rounded-2xl border border-sky-100 bg-sky-50 px-6 py-8 text-sky-900"><Activity className="h-5 w-5 animate-pulse text-sky-600" /><span className="font-medium">{label || 'Analysing recording…'}</span></div>;
}

function EvidenceSummary({ result }: { result: AnalysisResult }) {
  const synthetic = result.indicators.some((indicator) => indicator.kind === 'ai-generated' || indicator.kind === 'cloned-voice');
  const edited = result.indicators.some((indicator) => indicator.kind === 'editing');
  return <div className="rounded-2xl border border-sky-100 bg-white p-6 shadow-sm"><h3 className="text-lg font-semibold text-slate-900">What needs attention</h3><p className="mt-1 text-sm text-slate-500">The result is split into evidence types.</p><div className="mt-5 space-y-3"><EvidenceLine label="Synthetic / cloned voice" status={synthetic ? 'Found' : 'Not found'} danger={synthetic} /><EvidenceLine label="Edit or splice signal" status={edited ? 'Found' : 'Not found'} danger={edited} /><EvidenceLine label="Voice consistency" status={result.layerResults.find((layer) => layer.id === 'consistency')?.score && (result.layerResults.find((layer) => layer.id === 'consistency')?.score ?? 0) > 0.3 ? 'Review' : 'Within range'} danger={false} /></div><div className="mt-5 rounded-xl bg-sky-50 px-4 py-3 text-sm leading-relaxed text-sky-900">Open the evidence list below to see the exact timestamp and interpretation for each signal.</div></div>;
}

function EvidenceLine({ label, status, danger }: { label: string; status: string; danger: boolean }) {
  return <div className="flex items-center justify-between rounded-xl border border-slate-100 px-3 py-3"><span className="text-sm text-slate-600">{label}</span><span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${danger ? 'bg-red-50 text-red-700' : status === 'Review' ? 'bg-amber-50 text-amber-700' : 'bg-emerald-50 text-emerald-700'}`}>{status}</span></div>;
}

function HistoryView({ history, loading, refresh, onView }: { history: HistoryRow[]; loading: boolean; refresh: () => Promise<void>; onView: (row: HistoryRow) => void }) {
  return <div className="rounded-2xl border border-sky-100 bg-white p-6 shadow-sm"><div className="flex items-center justify-between gap-4"><div><h2 className="text-xl font-semibold text-slate-900">Analysis history</h2><p className="text-sm text-slate-500">Your recent recordings and their verification state.</p></div><button onClick={() => void refresh()} className="rounded-lg border border-sky-200 px-3 py-1.5 text-sm text-sky-700 hover:bg-sky-50">Refresh</button></div>{loading ? <p className="mt-6 text-sm text-slate-400">Loading history…</p> : history.length === 0 ? <p className="mt-6 rounded-xl bg-sky-50 px-4 py-6 text-center text-sm text-slate-500">No analyses yet.</p> : <div className="mt-5 space-y-2">{history.map((row) => <div key={row.id} className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-100 px-4 py-3 transition-colors hover:border-sky-200 hover:bg-sky-50/50"><FileAudio2 className="h-4 w-4 flex-shrink-0 text-sky-600" /><span className="min-w-0 flex-1 truncate text-sm font-medium text-slate-800">{row.file_name}</span><span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${row.verdict === 'genuine' ? 'bg-emerald-50 text-emerald-700' : row.verdict === 'spoof' ? 'bg-red-50 text-red-700' : 'bg-amber-50 text-amber-700'}`}>{row.verdict === 'genuine' ? 'Verified genuine' : row.verdict === 'spoof' ? 'Needs review' : 'Inconclusive'}</span><span className="hidden items-center gap-1 text-xs text-slate-400 sm:flex"><Clock3 className="h-3.5 w-3.5" />{new Date(row.created_at).toLocaleDateString()}</span><button onClick={() => onView(row)} className="text-sm font-medium text-sky-700 hover:text-sky-900">View</button></div>)}</div>}</div>;
}
