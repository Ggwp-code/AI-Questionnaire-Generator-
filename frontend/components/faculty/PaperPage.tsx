import { useCallback, useEffect, useState } from 'react';
import { exportJson, exportPdf, getPaper, options } from '../../services/tribunalApi';
import type { ApiError, ExportPartName } from '../../services/tribunalApi';
import type { Choice, Paper } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import { openPdf } from './openPdf';
import SlotCard from './SlotCard';
import { usePolling } from './usePolling';

const btn = 'rounded-full border border-warm px-4 py-1.5 text-sm hover:bg-warm/40';

export default function PaperPage({ pid }: { pid: string }) {
  const [paper, setPaper] = useState<Paper | null>(null);
  const [types, setTypes] = useState<Choice[]>([]);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [exportError, setExportError] = useState<ApiError | Error | null>(null);

  const load = useCallback(
    () => getPaper(pid).then((p) => { setPaper(p); setError(null); }, setError),
    [pid],
  );
  useEffect(() => {
    load();
    options().then((o) => setTypes(o.question_types), setError);
  }, [load]);

  const active = !!paper?.slots.some((s) => s.status === 'pending' || s.status === 'running');
  usePolling(load, active);

  const pdf = (part: ExportPartName) => {
    setExportError(null);
    exportPdf(pid, part).then((b) => openPdf(b), setExportError);
  };
  const json = () => {
    setExportError(null);
    exportJson(pid, 'key').then((doc) => {
      const url = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 2)], { type: 'application/json' }));
      const a = document.createElement('a');
      a.href = url;
      a.download = `paper-${pid}-key.json`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 60_000);
    }, setExportError);
  };

  const t = paper?.timings;
  return (
    <section className="space-y-4">
      <ErrorNotice error={error} />
      {paper && (
        <>
          <header className="space-y-1">
            <h1 className="font-display text-2xl font-bold">{paper.title}</h1>
            <p className="text-sm text-ink/60">
              <span>{paper.status}</span>
              {t?.first_question_seconds != null && <span className="ml-3">{`First question after ${t.first_question_seconds} s`}</span>}
              {t?.total_seconds != null && <span className="ml-3">{`Total ${t.total_seconds} s`}</span>}
            </p>
            {paper.error && <p className="text-sm text-red-800">{paper.error}</p>}
          </header>
          <div className="space-y-3">
            {paper.slots.map((s) => <SlotCard key={s.id} paper={paper} slot={s} types={types} onChanged={load} />)}
          </div>
          <div className="space-y-2">
            <ErrorNotice error={exportError} />
            <div className="flex flex-wrap gap-2">
              <button type="button" className={btn} onClick={() => pdf('paper')}>Paper (PDF)</button>
              <button type="button" className={btn} onClick={() => pdf('key')}>Answer key (PDF)</button>
              <button type="button" className={btn} onClick={json}>Answer key (JSON)</button>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
