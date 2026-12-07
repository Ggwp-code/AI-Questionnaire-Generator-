import React, { useEffect, useState } from 'react';
import { ApiError, clearDevUser, getDevUser, me } from './services/tribunalApi';
import type { User } from './services/tribunalTypes';
import { useRoute } from './components/faculty/route';
import { navigate } from './components/faculty/navigate';
import { LogOut } from 'lucide-react';
import DevSignIn from './components/faculty/DevSignIn';
import ErrorNotice from './components/faculty/ErrorNotice';
import DashboardPage from './components/faculty/DashboardPage';
import SubjectPage from './components/faculty/SubjectPage';
import PaperPage from './components/faculty/PaperPage';
import { ViewerProvider } from './components/faculty/PageViewer';

const App: React.FC = () => {
  const devMode = import.meta.env.VITE_AUTH_MODE === 'dev';
  const [signedIn, setSignedIn] = useState(() => !devMode || getDevUser() !== null);
  const [user, setUser] = useState<User | null>(null);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [route] = useRoute();

  // Access holds the session in production; a dev build only remembers the typed-in email.
  const signOut = () => {
    if (!devMode) return navigate('/cdn-cgi/access/logout');
    clearDevUser();
    setUser(null);
    setSignedIn(false);
  };

  useEffect(() => {
    if (!signedIn) return;
    me().then(setUser, setError);
  }, [signedIn]);

  let content: React.ReactNode;
  if (!signedIn) content = <DevSignIn onDone={() => setSignedIn(true)} />;
  else if (route.view === 'subject') content = <SubjectPage sid={route.sid} tab={route.tab} />;
  else if (route.view === 'paper') content = <PaperPage pid={route.pid} />;
  else content = <DashboardPage />;

  return (
    <div className="min-h-screen bg-paper font-sans text-ink">
      <header className="border-b border-warm-border bg-surface/70">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-6 gap-y-2 px-6 py-4">
          <nav className="flex items-center gap-6" aria-label="Main">
            <a href="#/" className="font-display text-lg font-bold text-accent">Tribunal</a>
            <a href="#/" className="text-sm hover:text-accent">Dashboard</a>
          </nav>
          <div className="flex min-w-0 items-center gap-3 text-sm">
            {/* a long address shrinks instead of pushing Sign out off a phone screen */}
            <span className="min-w-0 truncate">{user?.email}</span>
            {user?.is_admin && (
              <span className="rounded-full bg-accent/15 px-2.5 py-0.5 text-xs font-medium text-accent-hover">Admin</span>
            )}
            {signedIn && (
              <button type="button" onClick={signOut}
                className="inline-flex shrink-0 items-center gap-1 rounded-full border border-warm-border px-3 py-1 text-sm hover:bg-warm-100">
                <LogOut aria-hidden="true" className="h-4 w-4" />Sign out
              </button>
            )}
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-6xl space-y-4 px-6 py-8">
        <ErrorNotice error={error} />
        <ViewerProvider>
          {/* keyed by the page (not the tab), so each page fades in fresh and nothing of the last one lingers */}
          <div key={`${route.view}:${'sid' in route ? route.sid : 'pid' in route ? route.pid : ''}`} className="motion-safe:animate-rise">
            {content}
          </div>
        </ViewerProvider>
      </main>
    </div>
  );
};

export default App;
