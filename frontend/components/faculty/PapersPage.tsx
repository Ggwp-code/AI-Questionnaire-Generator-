import { useEffect, useState } from 'react';
import { listPapers } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { PaperSummary } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import PaperBuilder from './PaperBuilder';
import { formatHash } from './route';
import StatusBadge from './StatusBadge';
import { RowsPlaceholder } from './Skeleton';

export default function PapersPage({ sid }: { sid: string }) {
  const [papers, setPapers] = useState<PaperSummary[]>([]);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [building, setBuilding] = useState(false);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    let live = true;
    listPapers(sid).then((p) => { if (live) { setPapers(p); setLoaded(true); } }, (e) => live && setError(e));
    return () => { live = false; };
  }, [sid]);

  return (
    <section className="space-y-4">
      <ErrorNotice error={error} />
      <table className="w-full text-left text-sm text-ink">
        <thead><tr><th className="py-2">Paper</th><th>Status</th><th>Created</th><th>Template</th></tr></thead>
        <tbody>
          {papers.map((p) => (
            <tr key={p.id} className="border-t border-warm-border transition-colors hover:bg-warm-50">
              <td className="py-2"><a href={formatHash({ view: 'paper', pid: p.id })} className="text-accent hover:underline">{p.title}</a></td>
              <td><StatusBadge status={p.status} /></td>
              <td>{new Date(p.created_at).toLocaleString()}</td>
              <td>{`${p.template.name}, version ${p.template.version}`}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {!loaded && !error && <RowsPlaceholder label="Loading papers" />}
      {loaded && papers.length === 0 && <p className="text-ink/60">No papers yet. Build one to start.</p>}
      {building ? (
        <PaperBuilder sid={sid} onCreated={(pid) => { window.location.hash = formatHash({ view: 'paper', pid }); }} />
      ) : (
        <button type="button" onClick={() => setBuilding(true)}
          className="rounded-full bg-accent px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-hover">New paper</button>
      )}
    </section>
  );
}
