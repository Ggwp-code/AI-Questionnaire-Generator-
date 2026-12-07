import { useState } from 'react';
import { getPassage } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { Citation, Passage } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import { InlineViewer, useViewer } from './PageViewer';

const btn = 'rounded-full border border-warm-border px-3 py-1 text-xs hover:bg-warm-100 transition motion-safe:active:scale-[0.98]';

/** `owner` names this place for the page viewer: question, stem or part, and passage. */
export default function PassageViewer({ citation, owner }: { citation: Citation; owner: string }) {
  const viewer = useViewer();
  const [passage, setPassage] = useState<Passage | null>(null);
  const [error, setError] = useState<ApiError | Error | null>(null);

  const view = () => {
    setError(null);
    getPassage(citation.passage_id).then(setPassage, setError);
  };
  const open = () => viewer.open(citation.document_id, citation.page_number, owner);

  return (
    <div className="space-y-1">
      <span className="mr-2 text-sm">Cited page {citation.page_number}</span>
      <button type="button" onClick={view} className={btn}>View passage</button>
      <ErrorNotice error={error} />
      {passage && (
        <div className="rounded-lg bg-warm-50 p-3 text-sm">
          <p className="whitespace-pre-wrap">{passage.text}</p>
          <button type="button" onClick={open} className={`${btn} mt-2`}>Open page</button>
        </div>
      )}
      <InlineViewer owner={owner} />
    </div>
  );
}
