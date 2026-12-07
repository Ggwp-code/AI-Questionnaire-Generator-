import { useState } from 'react';
import { ApiError, editSlot } from '../../services/tribunalApi';
import type { DraftPart, Paper, RevisionContent, RubricItem, Slot } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';

interface Block { question: string; answer: string; rubric: RubricItem[]; options: string[] | null; correct: number | null }

const toBlock = (c: { question: string; answer: string; rubric: RubricItem[]; options: string[] | null; correct_option: number | null }): Block =>
  ({ question: c.question, answer: c.answer, rubric: c.rubric, options: c.options, correct: c.correct_option });

const field = 'w-full rounded-lg border border-warm-border px-2 py-1 text-sm';
const small = 'rounded-full border border-warm-border px-3 py-1 text-xs hover:bg-warm-100';

function BlockEditor({ block, onChange, prefix, group, stemOnly, errors }: {
  group: string; block: Block; onChange: (b: Block) => void; prefix: string; stemOnly?: boolean; errors?: string[];
}) {
  const lab = (n: string) => (prefix ? `${prefix} ${n}` : n[0].toUpperCase() + n.slice(1));
  const set = (p: Partial<Block>) => onChange({ ...block, ...p });
  const opts = block.options;
  return (
    <div className="space-y-2">
      {errors && errors.length > 0 && (
        <ul role="alert" className="list-disc pl-5 text-sm text-red-800">{errors.map((e, i) => <li key={i}>{e}</li>)}</ul>
      )}
      <label className="block text-sm">{stemOnly ? 'Stem' : lab('question')}
        <textarea className={field} value={block.question} onChange={(e) => set({ question: e.target.value })} />
      </label>
      {!stemOnly && (
        <>
          {opts && (
            <div className="space-y-1">
              {opts.map((o, i) => (
                <div key={i} className="flex items-center gap-2 text-sm">
                  <label><input type="radio" name={`${group}-${prefix}-correct`} checked={block.correct === i}
                    onChange={() => set({ correct: i })} /> {lab(`correct option ${i + 1}`)}</label>
                  <label className="flex-1">{lab(`option ${i + 1}`)}
                    <input className={field} value={o} onChange={(e) => set({ options: opts.map((x, j) => (j === i ? e.target.value : x)) })} />
                  </label>
                  <button type="button" className={small} onClick={() => set({
                    options: opts.filter((_, j) => j !== i),
                    correct: block.correct === null ? null : block.correct === i ? null : block.correct > i ? block.correct - 1 : block.correct,
                  })}>Remove option {i + 1}</button>
                </div>
              ))}
              <button type="button" className={small} onClick={() => set({ options: [...opts, ''] })}>Add option</button>
            </div>
          )}
          <label className="block text-sm">{lab('answer')}
            <textarea className={field} value={block.answer} onChange={(e) => set({ answer: e.target.value })} />
          </label>
          {block.rubric.map((r, i) => (
            <div key={i} className="flex gap-2 text-sm">
              <label className="flex-1">{lab(`rubric criterion ${i + 1}`)}
                <input className={field} value={r.criterion}
                  onChange={(e) => set({ rubric: block.rubric.map((x, j) => (j === i ? { ...x, criterion: e.target.value } : x)) })} />
              </label>
              <label>{lab(`rubric marks ${i + 1}`)}
                <input type="number" className={field} value={r.marks}
                  onChange={(e) => set({ rubric: block.rubric.map((x, j) => (j === i ? { ...x, marks: Number(e.target.value) } : x)) })} />
              </label>
            </div>
          ))}
        </>
      )}
    </div>
  );
}

export default function SlotEditor({ paper, slot, onSaved, onCancel }: {
  paper: Paper; slot: Slot; onSaved: () => void; onCancel?: () => void;
}) {
  const current = slot.revision!.content;
  const [top, setTop] = useState<Block>(toBlock(current));
  const [parts, setParts] = useState<Block[]>((current.parts ?? []).map(toBlock));
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [saving, setSaving] = useState(false);
  const hasParts = !!current.parts?.length;

  const save = () => {
    setSaving(true);
    setError(null);
    // Only the draft fields: the stored verification record is never sent back.
    const content: RevisionContent = {
      question: top.question,
      answer: top.answer,
      rubric: top.rubric,
      citations: current.citations,
      options: top.options,
      correct_option: top.correct,
      ...(hasParts && {
        parts: current.parts!.map((p, i): DraftPart => ({
          label: p.label, citations: p.citations,
          question: parts[i].question, answer: parts[i].answer, rubric: parts[i].rubric,
          options: parts[i].options, correct_option: parts[i].correct,
        })),
      }),
    };
    editSlot(paper.id, slot.number, content).then(onSaved, (e) => { setError(e); setSaving(false); });
  };

  const details = error && 'details' in error ? (error as ApiError).details : [];
  const labels = (current.parts ?? []).map((p) => `part ${p.label}`.toLowerCase());
  const partErrors = (i: number) => details.filter((d) => d.toLowerCase().includes(labels[i]));
  const rest = details.filter((d) => !labels.some((l) => d.toLowerCase().includes(l)));
  const shown = error instanceof ApiError ? new ApiError(error.status, error.code, error.message, rest) : error;

  return (
    <div className="space-y-3 rounded-xl border border-warm-border p-3">
      <ErrorNotice error={shown} />
      <BlockEditor group={slot.id} block={top} onChange={setTop} prefix="" stemOnly={hasParts} />
      {parts.map((b, i) => (
        <fieldset key={i} className="space-y-2 rounded-lg border border-warm-border p-3">
          <legend className="px-1 text-sm font-medium">Part {current.parts![i].label}</legend>
          <BlockEditor group={slot.id} block={b} prefix={`Part ${current.parts![i].label}`} errors={partErrors(i)}
            onChange={(nb) => setParts(parts.map((x, j) => (j === i ? nb : x)))} />
        </fieldset>
      ))}
      <div className="flex gap-2">
        <button type="button" disabled={saving} onClick={save}
          className="rounded-full bg-accent px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-hover">Save</button>
        {onCancel && <button type="button" onClick={onCancel} className={small}>Cancel</button>}
      </div>
    </div>
  );
}
