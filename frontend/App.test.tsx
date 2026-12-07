import { act, cleanup, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('./services/tribunalApi', async (orig) => ({
  ...(await orig<typeof import('./services/tribunalApi')>()),
  me: vi.fn(),
  listSubjects: vi.fn(),
  getDashboard: vi.fn(),
  getDevUser: vi.fn(),
  setDevUser: vi.fn(),
  clearDevUser: vi.fn(),
}));
vi.mock('./components/faculty/navigate', () => ({ navigate: vi.fn() }));
import { clearDevUser, getDashboard, getDevUser, listSubjects, me } from './services/tribunalApi';
import { navigate } from './components/faculty/navigate';
import userEvent from '@testing-library/user-event';
import App from './App';

const EMPTY = { user: { email: 'me@x.y', is_admin: false },
  counts: { subjects: 0, documents: 0, papers: 0, awaiting_approval: 0 }, recent_papers: [], subjects: [] };

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(me).mockResolvedValue({ id: 'u1', email: 'me@x.y', is_admin: false });
  vi.mocked(listSubjects).mockResolvedValue([]);
  vi.mocked(getDashboard).mockResolvedValue(EMPTY);
  window.location.hash = '';
});
afterEach(() => { cleanup(); vi.unstubAllEnvs(); });

describe('App', () => {
  it('shows the top bar and opens the dashboard by default', async () => {
    vi.stubEnv('VITE_AUTH_MODE', 'prod');
    render(<App />);
    expect(screen.getByText('Tribunal')).toBeTruthy();
    expect(screen.getByRole('link', { name: 'Dashboard' }).getAttribute('href')).toBe('#/');
    expect(await screen.findByText('me@x.y')).toBeTruthy();
    expect(await screen.findByText('Welcome back')).toBeTruthy();
    expect(screen.queryByText('Admin')).toBeNull();
  });
  it('labels an administrator', async () => {
    vi.stubEnv('VITE_AUTH_MODE', 'prod');
    vi.mocked(me).mockResolvedValue({ id: 'u1', email: 'me@x.y', is_admin: true });
    render(<App />);
    expect((await screen.findByText('Admin')).className).toMatch(/text-accent-hover/);
  });
  it('never renders DevSignIn in a non-dev build', async () => {
    vi.stubEnv('VITE_AUTH_MODE', 'prod');
    vi.mocked(getDevUser).mockReturnValue(null);
    render(<App />);
    await screen.findByText('me@x.y');
    expect(screen.queryByRole('button', { name: 'Sign in' })).toBeNull();
  });
  it('renders DevSignIn in dev mode without a stored user', async () => {
    vi.stubEnv('VITE_AUTH_MODE', 'dev');
    vi.mocked(getDevUser).mockReturnValue(null);
    render(<App />);
    expect(await screen.findByRole('button', { name: 'Sign in' })).toBeTruthy();
    expect(screen.getByLabelText('Email')).toBeTruthy();
  });
  it('ignores a stored dev user in a non-dev build and sends no X-Dev-User', async () => {
    vi.stubEnv('VITE_AUTH_MODE', 'prod');
    const actual = await vi.importActual<typeof import('./services/tribunalApi')>('./services/tribunalApi');
    vi.mocked(getDevUser).mockImplementation(actual.getDevUser);
    vi.mocked(me).mockImplementation(actual.me);
    vi.mocked(listSubjects).mockImplementation(actual.listSubjects);
    vi.mocked(getDashboard).mockImplementation(actual.getDashboard);
    localStorage.setItem('tribunal.devUser', 'stored@x.y');
    const fetchMock = vi.fn(async (url: string) =>
      new Response(JSON.stringify(url.endsWith('/me') ? { id: 'u1', email: 'me@x.y', is_admin: false }
        : url.endsWith('/dashboard') ? EMPTY : []), { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    render(<App />);
    await screen.findByText('me@x.y');
    expect(screen.queryByRole('button', { name: 'Sign in' })).toBeNull();
    expect(fetchMock.mock.calls.length).toBeGreaterThan(1);
    for (const call of fetchMock.mock.calls) {
      expect(new Headers((call[1] as RequestInit).headers).has('X-Dev-User')).toBe(false);
    }
    localStorage.clear();
    vi.unstubAllGlobals();
  });

  it('signs out through Cloudflare Access in a production build', async () => {
    vi.stubEnv('VITE_AUTH_MODE', 'prod');
    render(<App />);
    await userEvent.click(await screen.findByRole('button', { name: 'Sign out' }));
    expect(navigate).toHaveBeenCalledWith('/cdn-cgi/access/logout');
  });
  it('signs out to the dev sign-in in a dev build', async () => {
    vi.stubEnv('VITE_AUTH_MODE', 'dev');
    vi.mocked(getDevUser).mockReturnValue('me@x.y');
    render(<App />);
    await userEvent.click(await screen.findByRole('button', { name: 'Sign out' }));
    expect(clearDevUser).toHaveBeenCalled();
    expect(navigate).not.toHaveBeenCalled();
    expect(await screen.findByRole('button', { name: 'Sign in' })).toBeTruthy();
  });

  it('fades each page in and drops the old page on a route change', async () => {
    vi.stubEnv('VITE_AUTH_MODE', 'prod');
    vi.mocked(getDashboard).mockReturnValue(new Promise(() => {}));
    const { container } = render(<App />);
    expect(container.querySelector('main > [class*="motion-safe:animate-rise"]')).toBeTruthy();
    expect(await screen.findByText('Loading dashboard')).toBeTruthy();
    await act(async () => { window.location.hash = '#/subjects/s1/library'; window.dispatchEvent(new HashChangeEvent('hashchange')); });
    expect(screen.queryByText('Loading dashboard')).toBeNull();
  });

  it('keeps Sign out reachable on a narrow screen', async () => {
    vi.stubEnv('VITE_AUTH_MODE', 'prod');
    render(<App />);
    const out = await screen.findByRole('button', { name: 'Sign out' });
    expect(out.className).toMatch(/shrink-0/);
    expect(screen.getByText('me@x.y').className).toMatch(/truncate/);
    expect(out.closest('header')!.firstElementChild!.className).toMatch(/flex-wrap/);
  });
});
