import { useRef, useState } from 'react';
import { listSlotSteps } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { Step } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import { Loading, Skeleton } from './Skeleton';

const NAMES: Record<string, string> = {
  reader: 'Reader', writer: 'Writer', structure: 'Structure check', codegen: 'Code gen',
  verification: 'Verification', review: 'Review', reasoner: 'Reasoner', output: 'Output',
};

// The stage a step sends the work back to, from the outcomes the pipeline writes; undefined when it sends nothing back.
function returnedTo(s: Step): string | undefined {
  if (s.stage === 'structure' && s.outcome === 'fail') return 'writer';
  if ((s.stage === 'review' || s.stage === 'reasoner') && s.outcome === 'revise_question') return 'writer';
  if ((s.stage === 'review' || s.stage === 'reasoner') && s.outcome === 'fix_verifier') return 'codegen';
  return undefined;
}

export default function StageHistory({ pid, n }: { pid: string; n: number }) {
  const [open, setOpen] = useState(false);
  const [steps, setSteps] = useState<Step[] | null>(null);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const loading = useRef(false);

  // Each expand fetches afresh, since the steps grow while a question is made; one request at a time.
  const toggle = () => {
    const next = !open;
    setOpen(next);
    if (next && !loading.current) {
      loading.current = true;
      setError(null);
      listSlotSteps(pid, n).then(setSteps, setError).finally(() => { loading.current = false; });
    }
  };

  return (
    <section className="text-sm">
      <button type="button" aria-expanded={open} onClick={toggle}
        className="rounded-full border border-warm-border px-3 py-1 hover:bg-warm-100">How this question was made</button>
      {open && (
        <div className="mt-2">
          <ErrorNotice error={error} />
          {!steps && !error && (
            <Loading label="Loading stage history">
              <div className="space-y-2"><Skeleton className="h-4 w-3/4" /><Skeleton className="h-4 w-2/3" /><Skeleton className="h-4 w-1/2" /></div>
            </Loading>
          )}
          {steps && steps.length === 0 && <p>No stages recorded yet.</p>}
          {steps && steps.length > 0 && (
            <ol className="space-y-1">
              {steps.map((s, i) => {
                const back = returnedTo(s);
                return (
                  <li key={i}>
                    <strong>{NAMES[s.stage] ?? s.stage}</strong>{` | attempt ${s.attempt} | ${s.outcome}`}
                    {back && <span className="ml-2 font-medium text-amber-800">Returned to {NAMES[back]}</span>}
                    {s.feedback && <p className="pl-4 text-ink/70">{s.feedback}</p>}
                  </li>
                );
              })}
            </ol>
          )}
        </div>
      )}
    </section>
  );
}
