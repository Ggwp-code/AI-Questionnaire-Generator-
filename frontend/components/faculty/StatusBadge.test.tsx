import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import StatusBadge from './StatusBadge';

afterEach(cleanup);

describe('StatusBadge', () => {
  it.each([
    ['queued', 'Queued'], ['processing', 'Processing'], ['ready', 'Ready'], ['running', 'Generating'],
    ['pending', 'Pending'], ['drafted', 'Drafted'], ['needs_review', 'Needs review'],
    ['evidence_gap', 'Evidence gap'], ['approved', 'Approved'], ['failed', 'Failed'],
  ])('labels %s as %s', (status, label) => {
    render(<StatusBadge status={status} />);
    expect(screen.getByText(label)).toBeTruthy();
  });

  it('shows an unknown status as its own word', () => {
    render(<StatusBadge status="archived" />);
    expect(screen.getByText('archived')).toBeTruthy();
  });

  it('colours by meaning, never by colour alone', () => {
    render(<><StatusBadge status="failed" /><StatusBadge status="approved" /></>);
    expect(screen.getByText('Failed').className).toMatch(/red/);
    expect(screen.getByText('Approved').className).toMatch(/green/);
  });

  it('uses colours the theme defines and readable text on the busy tone', () => {
    render(<><StatusBadge status="queued" /><StatusBadge status="running" /></>);
    expect(screen.getByText('Queued').className).toMatch(/bg-warm-100/);
    expect(screen.getByText('Generating').className).toMatch(/text-accent-hover/);
  });

  it('never pulses a label', () => {
    const { container } = render(<>{['queued', 'running', 'processing', 'ready', 'failed'].map((s) => <StatusBadge key={s} status={s} />)}</>);
    expect(container.innerHTML).not.toMatch(/animate-pulse/);
  });
});
