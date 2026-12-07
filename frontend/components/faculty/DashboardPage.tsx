import { useEffect, useState } from 'react';
import { BookOpen, FileText, FolderOpen, Hourglass } from 'lucide-react';
import { createSubject, getDashboard } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { Dashboard } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import StatusBadge from './StatusBadge';
import { formatHash } from './route';
import { timeAgo } from './timeAgo';
import { plural } from './plural';
import CountUp from './CountUp';
import { Loading, Skeleton, Spinner } from './Skeleton';

const panel = 'rounded-2xl bg-surface p-5 shadow-sm';
const button = 'rounded-full bg-accent px-5 py-2 text-sm font-medium text-white hover:bg-accent-hover transition motion-safe:active:scale-[0.98]';

function Tile({ label, value, icon: Icon }: { label: string; value: number; icon: typeof BookOpen }) {
  return (
    <div className={`${panel} flex flex-col gap-1`}>
      <Icon aria-hidden="true" className="h-5 w-5 text-accent" />
      <p className="font-display text-3xl font-bold"><CountUp value={value} /></p>
      <p className="text-sm text-ink/70">{label}</p>
    </div>
  );
}

export default function DashboardPage() {
  const [data, setData] = useState<Dashboard | null>(null);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [name, setName] = useState('');
  const [creating, setCreating] = useState(false);

  useEffect(() => {
    let live = true;
    getDashboard().then((d) => { if (live) setData(d); }, (e) => live && setError(e));
    return () => { live = false; };
  }, []);

  const create = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || creating) return;
    setCreating(true);
    try {
      await createSubject(name.trim());
      setName('');
      setData(await getDashboard());
      setError(null);
    } catch (err) {
      setError(err as Error);
    } finally {
      setCreating(false);
    }
  };

  return (
    <section className="space-y-6">
      <div>
        <h1 className="font-display text-3xl font-bold">Welcome back</h1>
        <p className="text-sm text-ink/70">Your subjects, their material and the papers built from it.</p>
      </div>
      <ErrorNotice error={error} />
      {!data && !error && (
        <Loading label="Loading dashboard">
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
            {[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-28 rounded-2xl" />)}
          </div>
          <div className="mt-6 grid gap-6 md:grid-cols-5">
            <div className="space-y-3 md:col-span-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-12" />)}</div>
            <div className="space-y-3 md:col-span-2">{[0, 1].map((i) => <Skeleton key={i} className="h-20 rounded-xl" />)}</div>
          </div>
        </Loading>
      )}
      {data && (
        <>
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
            <Tile label="Subjects" value={data.counts.subjects} icon={FolderOpen} />
            <Tile label="Documents" value={data.counts.documents} icon={BookOpen} />
            <Tile label="Papers" value={data.counts.papers} icon={FileText} />
            <Tile label="Waiting for approval" value={data.counts.awaiting_approval} icon={Hourglass} />
          </div>
          <div className="grid gap-6 md:grid-cols-5">
            <div className={`${panel} space-y-3 md:col-span-3`}>
              <h2 className="font-display text-lg font-semibold">Recent papers</h2>
              {data.recent_papers.length === 0 && (
                <p className="text-sm text-ink/60">No papers yet. Open a subject to build one.</p>
              )}
              <ul className="divide-y divide-warm-border">
                {data.recent_papers.map((p, i) => (
                  <li key={p.id} className="motion-safe:animate-rise" style={{ animationDelay: `${Math.min(i, 8) * 40}ms` }}>
                    <a href={formatHash({ view: 'paper', pid: p.id })}
                      className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg px-2 py-3 transition hover:bg-warm-50 hover:text-accent">
                      <span className="font-medium">{p.title}</span>
                      <span className="text-sm text-ink/70">{p.subject_name}</span>
                      <StatusBadge status={p.status} />
                      {p.status === 'drafted' && (
                        <span className="text-sm text-ink/70">{p.approved} of {p.questions} approved</span>
                      )}
                      <span className="ml-auto text-xs text-ink/60">{timeAgo(p.created_at)}</span>
                    </a>
                  </li>
                ))}
              </ul>
            </div>
            <div className={`${panel} space-y-3 md:col-span-2`}>
              <h2 className="font-display text-lg font-semibold">Your subjects</h2>
              {data.subjects.length === 0 && <p className="text-sm text-ink/60">No subjects yet. Create one to start.</p>}
              <ul className="space-y-2">
                {data.subjects.map((s, i) => (
                  <li key={s.id} className="motion-safe:animate-rise" style={{ animationDelay: `${Math.min(i, 8) * 40}ms` }}>
                    <a href={formatHash({ view: 'subject', sid: s.id, tab: 'library' })}
                      className="block rounded-xl border border-warm-border px-4 py-3 transition hover:border-accent hover:shadow-md motion-safe:hover:-translate-y-0.5">
                      <span className="flex items-center justify-between">
                        <span className="font-medium">{s.name}</span>
                        <span className="text-xs text-ink/60">{s.role}</span>
                      </span>
                      <span className="mt-1 flex flex-wrap gap-x-3 text-sm text-ink/70">
                        {s.documents === 0 ? <span>No documents yet</span> : (
                          <>
                            <span>{plural(s.documents, 'document')}</span>
                            <span>{plural(s.topics, 'topic')}</span>
                            <span>{plural(s.papers, 'paper')}</span>
                          </>
                        )}
                      </span>
                    </a>
                  </li>
                ))}
              </ul>
              <form onSubmit={create} className="flex flex-wrap items-end gap-3 pt-2">
                <label className="text-sm">
                  Subject name
                  <input value={name} onChange={(e) => setName(e.target.value)}
                    className="mt-1 block rounded-lg border border-warm-border px-3 py-2" />
                </label>
                <button type="submit" disabled={creating} className={`${button} inline-flex items-center gap-1 disabled:opacity-60`}>
                  {creating ? <><Spinner />Creating...</> : 'Create subject'}
                </button>
              </form>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
