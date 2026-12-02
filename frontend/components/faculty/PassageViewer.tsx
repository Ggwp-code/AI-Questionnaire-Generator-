import { useState } from 'react';
import { fetchDocumentPdf, getPassage } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { Citation, Passage } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import { openPdf } from './openPdf';

const btn = 'rounded-full border border-warm px-3 py-1 text-xs hover:bg-warm/40';

export default function PassageViewer({ citation }: { citation: Citation }) {
  const [passage, setPassage] = useState<Passage | null>(null);
  const [error, setError] = useState<ApiError | Error | null>(null);

  const view = () => {
    setError(null);
    getPassage(citation.passage_id).then(setPassage, setError);
  };
  const open = () => {
    setError(null);
    fetchDocumentPdf(citation.document_id).then((b) => openPdf(b, citation.page_number), setError);
  };

  return (
    <div className="space-y-1">
      <span className="mr-2 text-sm">Cited page {citation.page_number}</span>
      <button type="button" onClick={view} className={btn}>View passage</button>
      <ErrorNotice error={error} />
      {passage && (
        <div className="rounded-lg bg-warm/30 p-3 text-sm">
          <p className="whitespace-pre-wrap">{passage.text}</p>
          <button type="button" onClick={open} className={`${btn} mt-2`}>Open page</button>
        </div>
      )}
    </div>
  );
}
