import { useState } from 'react';
import { ApiError, approveSlot, regenerateSlot } from '../../services/tribunalApi';
import type { Choice, Paper, RevisionContent, RubricItem, Slot } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import PassageViewer from './PassageViewer';
import SlotEditor from './SlotEditor';
import StageHistory from './StageHistory';
import StatusBadge from './StatusBadge';

const SHOWN = ['drafted', 'needs_review', 'approved'];
const btn = 'rounded-full border border-warm-border px-3 py-1 text-sm hover:bg-warm-100 disabled:opacity-50 transition motion-safe:active:scale-[0.98]';

function Body({ c, slot, scope }: { c: { question: string; answer: string; rubric: RubricItem[]; options: string[] | null; correct_option: number | null; citations: string[] }; slot: Slot; scope: string }) {
  const cites = slot.citations.filter((x) => c.citations.includes(x.passage_id));
  return (
    <div className="space-y-1 text-sm">
      <p className="whitespace-pre-wrap">{c.question}</p>
      {c.options && (
        <ol className="list-[upper-alpha] pl-6">
          {c.options.map((o, i) => <li key={i}>{o}</li>)}
        </ol>
      )}
      {c.options && c.correct_option != null && c.options[c.correct_option] != null && (
        <p><strong>Correct option:</strong> {`${String.fromCharCode(65 + c.correct_option)}. ${c.options[c.correct_option]}`}</p>
      )}
      {c.answer && <p><strong>Answer:</strong> {c.answer}</p>}
      {c.rubric.length > 0 && (
        <ul className="list-disc pl-6">{c.rubric.map((r, i) => <li key={i}>{r.criterion} ({r.marks})</li>)}</ul>
      )}
      {cites.map((x) => <PassageViewer key={x.passage_id} citation={x} owner={`citation:${slot.number}:${scope}:${x.passage_id}`} />)}
    </div>
  );
}

export default function SlotCard({ paper, slot, onChanged, types = [], difficulties = [] }: {
  paper: Paper; slot: Slot; onChanged: () => void; types?: Choice[]; difficulties?: Choice[];
}) {
  const [editing, setEditing] = useState(false);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [working, setWorking] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const rev = slot.revision;
  const content: RevisionContent | undefined = rev?.content;
  const shown = SHOWN.includes(slot.status) && !!rev;
  const busy = slot.status === 'pending' || slot.status === 'running';
  // The backend stores a failing check only in review.verification, so fall back to it.
  const v = content?.verification ?? rev?.review?.verification;
  const disputed = rev?.review?.disputed;

  const run = (p: Promise<unknown>, staleOn409 = false) => {
    setError(null);
    setWorking(true);
    p.finally(() => setWorking(false)).then(() => { setNote(null); onChanged(); }, (e) => {
      if (staleOn409 && e instanceof ApiError && e.status === 409) {
        setNote('This question changed since you opened it. The current version is shown below.');
        onChanged();
      } else setError(e);
    });
  };

  return (
    <article className="space-y-2 rounded-2xl border border-warm-border p-4">
      <h3 className="font-medium">Question {slot.number}</h3>
      <p className="text-xs text-ink/60">
        <span>{types.find((t) => t.key === slot.question_type)?.label ?? slot.question_type}</span>
        {` | ${slot.marks} marks | ${slot.topic_title} | `}
        <StatusBadge status={slot.status} />
      </p>
      {slot.status_detail && <p className="text-sm">{slot.status_detail}</p>}
      {slot.status === 'evidence_gap' && <p className="text-sm text-ink/60">Add a book that covers this topic, or choose another topic.</p>}
      {note && <p role="status" className="text-sm text-amber-800">{note}</p>}
      <ErrorNotice error={error} />
      {shown && content && !editing && (
        <>
          <Body c={content} slot={slot} scope="stem" />
          {content.parts?.map((p) => (
            <div key={p.label} className="ml-3 border-l border-warm-border pl-3">
              <p className="text-sm font-medium">Part {p.label}</p>
              <Body c={p} slot={slot} scope={p.label} />
            </div>
          ))}
          {disputed && (
            <div className="text-sm">
              <p>Reviewer verdict: {disputed.verdict}</p>
              <ul className="list-disc pl-6">{disputed.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>
            </div>
          )}
          {v && (
            <div className="text-sm">
              <p>Arithmetic check: {v.status}</p>
              <p>{v.detail}</p>
              {v.expression && <p>Expression: {v.expression}</p>}
            </div>
          )}
        </>
      )}
      {editing && <SlotEditor paper={paper} slot={slot} types={types} difficulties={difficulties} onCancel={() => setEditing(false)}
        onSaved={() => { setEditing(false); onChanged(); }} />}
      <StageHistory pid={paper.id} n={slot.number} />
      <div className="flex gap-2">
        {shown && !editing && <button type="button" className={btn} onClick={() => setEditing(true)}>Edit</button>}
        {confirming ? (
          <>
            <button type="button" className={btn} disabled={working}
              onClick={() => { setConfirming(false); run(regenerateSlot(paper.id, slot.number)); }}>Discard approval and regenerate</button>
            <button type="button" className={btn} onClick={() => setConfirming(false)}>Cancel</button>
          </>
        ) : (
          <button type="button" className={btn} disabled={busy || working}
            onClick={() => (slot.status === 'approved' ? setConfirming(true) : run(regenerateSlot(paper.id, slot.number)))}>Regenerate</button>
        )}
        {rev && (slot.status === 'drafted' || slot.status === 'needs_review') && (
          <button type="button" className="rounded-full bg-accent px-4 py-1 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-50"
            disabled={working} onClick={() => run(approveSlot(paper.id, slot.number, rev.id), true)}>Approve</button>
        )}
      </div>
    </article>
  );
}
