import { jsPDF } from 'jspdf';
import type { AnalysisResult } from './types';
import { kindColor } from '@/components/AudioUploader';

export function generateReport(result: AnalysisResult) {
  const doc = new jsPDF({ unit: 'pt', format: 'a4' });
  const W = doc.internal.pageSize.getWidth();
  const H = doc.internal.pageSize.getHeight();
  const M = 48;
  let y = M;

  const ensure = (need: number) => {
    if (y + need > H - M) {
      doc.addPage();
      y = M;
    }
  };

  // header
  doc.setFillColor(2, 132, 199);
  doc.rect(0, 0, W, 72, 'F');
  doc.setTextColor(255, 255, 255);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(20);
  doc.text('VoxGuard Forensic Report', M, 44);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(10);
  doc.text(`Generated ${new Date().toLocaleString()}`, W - M, 44, { align: 'right' });
  y = 100;

  doc.setTextColor(15, 23, 42);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(14);
  doc.text('Verdict', M, y);
  y += 22;
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(11);
  const verdictLine =
    result.verdict === 'genuine'
      ? 'GENUINE - the recording is consistent with an authentic, unmodified voice capture.'
      : result.verdict === 'spoof'
        ? 'FAKE / POTENTIAL SPOOF - supporting synthetic or manipulation evidence was found.'
        : 'INCONCLUSIVE - mixed evidence; treat the file as unverified.';
  doc.text(verdictLine, M, y, { maxWidth: W - 2 * M });
  y += 34;

  // file facts
  doc.setFont('helvetica', 'bold');
  doc.text('File under analysis', M, y);
  y += 18;
  doc.setFont('helvetica', 'normal');
  const facts = [
    `Name: ${result.fileName}`,
    `Duration: ${result.durationSeconds.toFixed(2)} s`,
    `Sample rate: ${result.sampleRate} Hz, ${result.channels} channel(s)`,
    `Bitrate: ${result.bitRateHint}`,
    `Decision confidence: ${(result.confidence * 100).toFixed(0)}%`,
    `Risk level: ${result.riskLevel}`,
    `Detector state: ${result.modelSource === 'trained' ? 'trained model' : 'statistical mode (model not trained)'}`,
  ];
  facts.forEach((f) => {
    doc.text(f, M + 12, y);
    y += 16;
  });
  y += 8;

  // localization summary
  ensure(90);
  doc.setFont('helvetica', 'bold');
  doc.text('Localization', M, y);
  y += 18;
  doc.setFont('helvetica', 'normal');
  doc.text(
    `Synthetic / cloned-voice signals: ${result.aiPercent > 0 ? 'found in flagged segments' : 'not found'}.`,
    M + 12,
    y
  );
  y += 16;
  doc.text(`Edit / splice signals: ${result.editedPercent > 0 ? 'found in flagged segments' : 'not found'}.`, M + 12, y);
  y += 16;
  doc.text(
    'Flagged time ranges are evidence locations, not exact legal proof of an edit boundary.',
    M + 12,
    y,
    { maxWidth: W - 2 * M - 12 }
  );
  y += 34;

  // layer results
  ensure(120);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(14);
  doc.text('Layer-by-layer findings', M, y);
  y += 20;
  doc.setFontSize(11);
  result.layerResults.forEach((l) => {
    ensure(70);
    doc.setFont('helvetica', 'bold');
    doc.text(`${l.name} - ${l.score > 0.5 ? 'irregular' : l.score > 0.25 ? 'review' : 'within range'}`, M + 12, y);
    y += 15;
    doc.setFont('helvetica', 'normal');
    const lines = doc.splitTextToSize(l.summary, W - 2 * M - 24) as string[];
    lines.forEach((ln) => {
      doc.text(ln, M + 24, y);
      y += 14;
    });
    y += 6;
  });

  // indicators
  ensure(120);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(14);
  doc.text('Supporting indicators', M, y);
  y += 20;
  doc.setFontSize(11);
  if (!result.indicators.length) {
    doc.setFont('helvetica', 'normal');
    doc.text('None. The file behaves like a natural capture across all layers.', M + 12, y);
    y += 20;
  }
  result.indicators.forEach((ind) => {
    ensure(70);
    doc.setFont('helvetica', 'bold');
    doc.text(ind.label, M + 12, y);
    y += 14;
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(100, 116, 139);
    const lines = doc.splitTextToSize(`${ind.layer} (severity ${(ind.severity * 100).toFixed(0)}%): ${ind.detail}`, W - 2 * M - 24) as string[];
    lines.forEach((ln) => {
      doc.text(ln, M + 24, y);
      y += 13;
    });
    doc.setTextColor(15, 23, 42);
    y += 6;
  });

  // suspicious segments
  const sus = result.segments.filter((s) => s.suspicious);
  ensure(120);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(14);
  doc.text('Flagged time ranges', M, y);
  y += 20;
  doc.setFontSize(11);
  if (!sus.length) {
    doc.setFont('helvetica', 'normal');
    doc.text('No suspicious segments were flagged.', M + 12, y);
    y += 20;
  }
  sus.forEach((s) => {
    ensure(50);
    doc.setFont('helvetica', 'bold');
    doc.text(`${s.start.toFixed(2)}s - ${s.end.toFixed(2)}s`, M + 12, y);
    y += 14;
    doc.setFont('helvetica', 'normal');
    const lines = doc.splitTextToSize(`${s.kinds.join(', ')}: ${s.reasons.join('; ')}`, W - 2 * M - 24) as string[];
    lines.forEach((ln) => {
      doc.text(ln, M + 24, y);
      y += 13;
    });
    y += 4;
  });

  // footer on each page
  const pages = doc.getNumberOfPages();
  for (let p = 1; p <= pages; p++) {
    doc.setPage(p);
    doc.setFontSize(9);
    doc.setTextColor(148, 163, 184);
    doc.text(
      'VoxGuard AI audio forensics - findings are probabilistic evidence, not legal proof.',
      M,
      H - 24
    );
    doc.text(`Page ${p} of ${pages}`, W - M, H - 24, { align: 'right' });
  }
  void kindColor; // palette kept consistent with the app UI

  doc.save(`voxguard-report-${result.fileName.replace(/\.[^.]+$/, '')}.pdf`);
}
