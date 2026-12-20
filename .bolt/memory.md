# Project memory

## Product intent & audience

- VoxGuard: AI-powered audio deepfake/manipulation detection. Users upload or record audio (WAV, MP3, M4A, FLAC, OGG, OPUS, plus in-app mic recording) and get a forensic verdict: genuine, fake, or inconclusive, with flagged timestamps and evidence-based explanations.
- Verdict language rules (user-emphasized):
  - Genuine → plain green "Verified genuine" state; no explanations, no percentages, no fake-vs-real scores.
  - Fake → state spoof reason(s): AI-generated, cloned, edited/spliced, unusual breath patterns, broken ENF layer — no numeric fakeness percentages.
  - Percentages removed from visible report and PDF.
- Audience expects a professional forensic-assistant dashboard: waveform/spectrogram playback, flagged segments, PDF report export, training dashboard with persisted history.

## Brand personality & voice

- Professional, precise, honest about limitations; explanatory rather than alarmist.
- Voice avoids alarmist numeric claims; leads with a clear verdict then evidence.

## Visual design & UX direction

- Light theme (white/light background) with medium-blue primary accent (buttons, highlights, key actions); dark grey readable text; minimalist responsive sidebar navigation (desktop/tablet/mobile).
- Subtle hover effects; mic/audio-waveform motifs; green explicitly reserved for verified-genuine states.
- Analysis UI: waveform + spectrogram with red shading on flagged frames, amber lines at suspected edit points, click-to-seek; segment timeline with timestamps; detection-layer evidence panel; history view; training screen with live curves.

## Decisions, constraints & rationale

- Stack: Vite + React (JSX, Tailwind, lucide-react, `@/` alias per `.bolt/prompt`); no extra UI/icon packages unless necessary.
- Web-only environment: Python/FastAPI/PyTorch backend replaced by browser-side DSP across seven analysis layers (deepfake detection with AASIST-style attention-pooling net, segment localization, spectral analysis, edit/splice detection, compression analysis, breath & ENF consistency, evidence-based decision layer) — real analysis on actual audio, no dummy results.
- Detection reliability fixes (recent pass): fixed random untrained weights influencing verdicts; added conservative calibrated scoring to reduce false positives; invalid cached model weights now fall back to an untrained model shell instead of breaking/hiding the Model page; UI labels when model is untrained.
- Real backprop training pipeline with live loss/accuracy curves and holdout evaluation; trained weights persisted (browser + cloud DB); analyses saved to cloud and viewable in History.
- PDF report reflects verdict rules: green verified for genuine, spoof-type reasons for fake, no percentages.

## Open questions & assumptions

- Browser-side DSP is a stand-in for server-side PyTorch; production-grade accuracy would require server training/inference on real datasets.
- Whether user later wants an actual Python backend deployment is unresolved.
- Exact edit-boundary claims remain deliberately avoided until a validated localization model exists.