import { act, cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Dashboard } from '../../services/tribunalTypes';

vi.mock('../../services/tribunalApi', async (orig) => ({
  ...(await orig<typeof import('../../services/tribunalApi')>()),
  addMember: vi.fn(),
  listSubjects: vi.fn(),
  getDashboard: vi.fn(),
  updateSubject: vi.fn(),
}));
// The tabs have their own tests; here a stand-in reports a change the way the real tabs do.
vi.mock('./LibraryPage', () => ({
  default: ({ onChanged }: { onChanged?: () => void }) => <button type="button" onClick={onChanged}>Library content</button>,
}));
vi.mock('./TopicsPage', () => ({ default: () => <p>Topics content</p> }));
vi.mock('./PapersPage', () => ({ default: () => <p>Papers content</p> }));
import { ApiError, addMember, getDashboard, listSubjects, updateSubject } from '../../services/tribunalApi';
import SubjectPage from './SubjectPage';

const dash = (documents: number, subjects = true): Dashboard => ({
  user: { email: 'me@x.y', is_admin: false },
  counts: { subjects: 1, documents, papers: 5, awaiting_approval: 0 },
  recent_papers: [],
  subjects: subjects ? [{ id: 's1', name: 'Physics 101', role: 'owner', documents, topics: 8, papers: 5 }] : [],
});

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(listSubjects).mockResolvedValue([{ id: 's1', name: 'Physics 101', role: 'owner' }]);
  vi.mocked(getDashboard).mockResolvedValue(dash(3));
});
afterEach(cleanup);

describe('SubjectPage', () => {
  it('names the subject in a heading', async () => {
    render(<SubjectPage sid="s1" tab="topics" />);
    expect((await screen.findByRole('heading', { level: 1 })).textContent).toBe('Physics 101');
  });
  it('has the three tabs', () => {
    render(<SubjectPage sid="s1" tab="topics" />);
    for (const n of ['Library', 'Topics', 'Papers']) {
      expect(screen.getByRole('link', { name: n }).getAttribute('href')).toBe(`#/subjects/s1/${n.toLowerCase()}`);
    }
  });
  it('leads back to the dashboard', () => {
    render(<SubjectPage sid="s1" tab="topics" />);
    expect(screen.getByRole('link', { name: 'Dashboard' }).getAttribute('href')).toBe('#/');
  });
  it("shows the subject's counts", async () => {
    render(<SubjectPage sid="s1" tab="topics" />);
    for (const t of ['3 documents', '8 topics', '5 papers']) expect(await screen.findByText(t)).toBeTruthy();
  });
  it('refetches the counts when the tab changes', async () => {
    const { rerender } = render(<SubjectPage sid="s1" tab="topics" />);
    await screen.findByText('3 documents');
    rerender(<SubjectPage sid="s1" tab="papers" />);
    await vi.waitFor(() => expect(getDashboard).toHaveBeenCalledTimes(2));
  });
  it('refetches the counts after a change made in the tab', async () => {
    vi.mocked(getDashboard).mockResolvedValueOnce(dash(3)).mockResolvedValueOnce(dash(4));
    render(<SubjectPage sid="s1" tab="library" />);
    await screen.findByText('3 documents');
    await userEvent.click(screen.getByRole('button', { name: 'Library content' }));
    expect(await screen.findByText('4 documents')).toBeTruthy();
  });
  it('shows no counts for a subject missing from the dashboard', async () => {
    vi.mocked(getDashboard).mockResolvedValue(dash(3, false));
    render(<SubjectPage sid="s1" tab="topics" />);
    await screen.findByRole('heading', { level: 1 });
    await vi.waitFor(() => expect(getDashboard).toHaveBeenCalled());
    expect(screen.queryByText(/documents/)).toBeNull();
  });
  it('shows a dashboard error and still shows the tab', async () => {
    vi.mocked(getDashboard).mockRejectedValue(new ApiError(500, 'boom', 'Counts failed', []));
    render(<SubjectPage sid="s1" tab="topics" />);
    expect(await screen.findByText('Counts failed')).toBeTruthy();
    expect(screen.getByText('Topics content')).toBeTruthy();
  });
  it('adds a colleague and shows a refusal', async () => {
    vi.mocked(addMember).mockRejectedValue(new ApiError(403, 'forbidden', 'Not the owner', ['owners only']));
    render(<SubjectPage sid="s1" tab="library" />);
    expect(screen.getByRole('heading', { name: 'Members' })).toBeTruthy();
    await userEvent.type(screen.getByLabelText('Colleague email'), 'a@b.c');
    await userEvent.click(screen.getByRole('button', { name: 'Add colleague' }));
    expect(addMember).toHaveBeenCalledWith('s1', 'a@b.c');
    expect(await screen.findByText('Not the owner')).toBeTruthy();
    expect(screen.getByText('owners only')).toBeTruthy();
  });

  it('shows a header placeholder until the subject loads', async () => {
    let resolve: (v: { id: string; name: string; role: string }[]) => void = () => {};
    vi.mocked(listSubjects).mockReturnValue(new Promise((r) => { resolve = r; }));
    const { container } = render(<SubjectPage sid="s1" tab="topics" />);
    expect(screen.getByText('Loading subject')).toBeTruthy();
    expect(container.querySelectorAll('header .skeleton')).toHaveLength(2);
    resolve([{ id: 's1', name: 'Physics 101', role: 'owner' }]);
    expect((await screen.findByRole('heading', { level: 1 })).textContent).toBe('Physics 101');
    expect(screen.queryByText('Loading subject')).toBeNull();
  });

  it('drops the header placeholder when the subject is not in the list', async () => {
    vi.mocked(listSubjects).mockResolvedValue([]);
    render(<SubjectPage sid="s1" tab="topics" />);
    await vi.waitFor(() => expect(listSubjects).toHaveBeenCalled());
    await vi.waitFor(() => expect(screen.queryByText('Loading subject')).toBeNull());
  });

  it('keeps a counts placeholder until the counts arrive', async () => {
    let resolve: (d: Dashboard) => void = () => {};
    vi.mocked(getDashboard).mockReturnValue(new Promise((r) => { resolve = r; }));
    const { container } = render(<SubjectPage sid="s1" tab="topics" />);
    await screen.findByRole('heading', { level: 1 });
    expect(container.querySelectorAll('header .skeleton')).toHaveLength(1);
    await act(async () => { resolve(dash(3)); });
    expect(container.querySelectorAll('header .skeleton')).toHaveLength(0);
    expect(screen.getByText('3 documents')).toBeTruthy();
  });

  it('drops the header placeholder when the subject list fails', async () => {
    vi.mocked(listSubjects).mockRejectedValue(new ApiError(500, 'boom', 'Subjects failed', []));
    render(<SubjectPage sid="s1" tab="topics" />);
    expect(await screen.findByText('Subjects failed')).toBeTruthy();
    expect(screen.queryByText('Loading subject')).toBeNull();
  });

  it('shows the course code and lets the owner change it', async () => {
    vi.mocked(listSubjects).mockResolvedValue([{ id: 's1', name: 'Physics 101', role: 'owner', course_code: '21PH1' }]);
    vi.mocked(updateSubject).mockResolvedValue({ id: 's1', name: 'Physics 101', role: 'owner', course_code: '21PH2' });
    render(<SubjectPage sid="s1" tab="topics" />);
    const box = await screen.findByLabelText('Course code') as HTMLInputElement;
    expect(box.value).toBe('21PH1');
    await userEvent.clear(box);
    await userEvent.type(box, ' 21PH2 ');
    await userEvent.click(screen.getByRole('button', { name: 'Save course code' }));
    expect(updateSubject).toHaveBeenCalledWith('s1', { course_code: '21PH2' });
    expect(await screen.findByText('Course code saved.')).toBeTruthy();
  });

  it('clears the course code with no value, not an empty string', async () => {
    vi.mocked(listSubjects).mockResolvedValue([{ id: 's1', name: 'Physics 101', role: 'owner', course_code: '21PH1' }]);
    vi.mocked(updateSubject).mockResolvedValue({ id: 's1', name: 'Physics 101', role: 'owner', course_code: null });
    render(<SubjectPage sid="s1" tab="topics" />);
    await userEvent.clear(await screen.findByLabelText('Course code'));
    await userEvent.click(screen.getByRole('button', { name: 'Save course code' }));
    expect(updateSubject).toHaveBeenCalledWith('s1', { course_code: null });
  });

  it('shows a member the course code as text only', async () => {
    vi.mocked(listSubjects).mockResolvedValue([{ id: 's1', name: 'Physics 101', role: 'member', course_code: '21PH1' }]);
    render(<SubjectPage sid="s1" tab="topics" />);
    expect(await screen.findByText('Course code: 21PH1')).toBeTruthy();
    expect(screen.queryByLabelText('Course code')).toBeNull();
  });

  it('shows a refused course code change', async () => {
    vi.mocked(updateSubject).mockRejectedValue(new ApiError(403, 'forbidden', 'Not the owner', []));
    render(<SubjectPage sid="s1" tab="topics" />);
    await userEvent.type(await screen.findByLabelText('Course code'), 'X1');
    await userEvent.click(screen.getByRole('button', { name: 'Save course code' }));
    expect(await screen.findByText('Not the owner')).toBeTruthy();
  });
});
