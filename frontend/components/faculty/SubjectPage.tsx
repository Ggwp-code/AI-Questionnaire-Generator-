import { useEffect, useState } from 'react';
import { ApiError, addMember, getDashboard, listSubjects, updateSubject } from '../../services/tribunalApi';
import type { DashboardSubject } from '../../services/tribunalTypes';
import { formatHash, type Tab } from './route';
import ErrorNotice from './ErrorNotice';
import PapersPage from './PapersPage';
import LibraryPage from './LibraryPage';
import TopicsPage from './TopicsPage';
import { plural } from './plural';
import { Loading, Skeleton } from './Skeleton';

const TABS: [Tab, string][] = [['library', 'Library'], ['topics', 'Topics'], ['papers', 'Papers']];

export default function SubjectPage({ sid, tab }: { sid: string; tab: Tab }) {
  const [email, setEmail] = useState('');
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [nameError, setNameError] = useState<ApiError | Error | null>(null);
  const [countsError, setCountsError] = useState<ApiError | Error | null>(null);
  const [name, setName] = useState<string | null>(null);
  const [nameLoaded, setNameLoaded] = useState(false);
  const [counts, setCounts] = useState<DashboardSubject | null>(null);
  const [countsLoaded, setCountsLoaded] = useState(false);
  const [changes, setChanges] = useState(0);
  const [added, setAdded] = useState<string | null>(null);
  const [role, setRole] = useState<string | null>(null);
  const [code, setCode] = useState('');
  const [codeSaved, setCodeSaved] = useState(false);
  const [codeError, setCodeError] = useState<ApiError | Error | null>(null);

  useEffect(() => {
    let live = true;
    setNameLoaded(false);
    listSubjects().then((l) => {
      if (!live) return;
      const s = l.find((x) => x.id === sid);
      setName(s?.name ?? null);
      setRole(s?.role ?? null);
      setCode(s?.course_code ?? '');
      setNameLoaded(true); // a subject missing from the list (an administrator's view) has no name to wait for
    }, (e) => live && setNameError(e));
    return () => { live = false; };
  }, [sid]);

  // The header counts follow the tabs: refetched when the tab changes and after the user's own changes in a tab.
  useEffect(() => {
    let live = true;
    getDashboard().then((d) => {
      if (!live) return;
      setCounts(d.subjects.find((s) => s.id === sid) ?? null);
      setCountsLoaded(true);
      setCountsError(null);
    }, (e) => live && setCountsError(e));
    return () => { live = false; };
  }, [sid, tab, changes]);
  const onChanged = () => setChanges((n) => n + 1);

  const saveCode = async (e: React.FormEvent) => {
    e.preventDefault();
    setCodeSaved(false);
    try {
      const s = await updateSubject(sid, { course_code: code.trim() || null });
      setCode(s.course_code ?? '');
      setCodeSaved(true);
      setCodeError(null);
    } catch (err) {
      setCodeError(err as Error);
    }
  };

  const add = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!email.trim()) return;
    try {
      await addMember(sid, email.trim());
      setAdded(email.trim());
      setEmail('');
      setError(null);
    } catch (err) {
      setAdded(null);
      setError(err as Error);
    }
  };

  return (
    <section className="space-y-6">
      <nav aria-label="Breadcrumb" className="text-sm">
        <a href="#/" className="text-accent hover:underline">Dashboard</a>
        {name && <span className="text-ink/60"> / {name}</span>}
      </nav>
      <ErrorNotice error={nameError} />
      <header className="space-y-1">
        {!nameLoaded && !nameError && (
          <Loading label="Loading subject"><Skeleton className="h-9 w-64" /></Loading>
        )}
        {name && <h1 className="font-display text-3xl font-bold">{name}</h1>}
        {role === 'owner' ? (
          <form onSubmit={saveCode} className="flex flex-wrap items-end gap-2 pt-1">
            <label className="text-sm text-ink">
              Course code
              <input value={code} maxLength={50} onChange={(e) => { setCode(e.target.value); setCodeSaved(false); }}
                className="mt-1 block w-40 rounded-lg border border-warm-border px-3 py-1.5" />
            </label>
            <button type="submit" className="rounded-full bg-accent px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-hover transition motion-safe:active:scale-[0.98]">
              Save course code
            </button>
            {codeSaved && <p className="text-sm text-ink">Course code saved.</p>}
          </form>
        ) : code && <p className="text-sm text-ink/70">Course code: {code}</p>}
        {counts && (
          <p className="flex flex-wrap gap-x-4 text-sm text-ink/70">
            <span>{plural(counts.documents, 'document')}</span>
            <span>{plural(counts.topics, 'topic')}</span>
            <span>{plural(counts.papers, 'paper')}</span>
          </p>
        )}
        {!countsLoaded && !countsError && (
          <Loading label="Loading subject counts"><Skeleton className="mt-2 h-4 w-48" /></Loading>
        )}
      </header>
      <ErrorNotice error={codeError} />
      <ErrorNotice error={countsError} />
      <nav className="flex gap-2" aria-label="Subject sections">
        {TABS.map(([t, label]) => (
          <a key={t} href={formatHash({ view: 'subject', sid, tab: t })}
            aria-current={t === tab ? 'page' : undefined}
            className={`rounded-full px-4 py-1.5 text-sm ${t === tab ? 'bg-accent text-white' : 'bg-surface text-ink hover:text-accent'}`}>
            {label}
          </a>
        ))}
      </nav>
      <div className="rounded-2xl bg-surface p-5 shadow-sm">
        {tab === 'library' ? <LibraryPage sid={sid} onChanged={onChanged} />
          : tab === 'topics' ? <TopicsPage sid={sid} onChanged={onChanged} /> : <PapersPage sid={sid} />}
      </div>
      <div className="space-y-3 rounded-2xl bg-surface p-5 shadow-sm">
        <h2 className="font-display text-lg font-semibold">Members</h2>
        <form onSubmit={add} className="flex flex-wrap items-end gap-3">
          <label className="text-sm text-ink">
            Colleague email
            <input type="email" value={email} onChange={(e) => setEmail(e.target.value)}
              className="mt-1 block rounded-lg border border-warm-border px-3 py-2" />
          </label>
          <button type="submit" className="rounded-full bg-accent px-5 py-2 text-sm font-medium text-white hover:bg-accent-hover">
            Add colleague
          </button>
        </form>
        <ErrorNotice error={error} />
        {added && <p className="text-sm text-ink">Added {added}.</p>}
      </div>
    </section>
  );
}
