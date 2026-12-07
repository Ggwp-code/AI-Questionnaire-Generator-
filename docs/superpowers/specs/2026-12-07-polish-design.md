# Sign out, loading states and animations

Status: approved by the instructor on 2026-12-07.

## Why

The instructor asked for a way to sign out, for the simple animations agreed on 2026-12-06, and for the
loading states to stop looking off. Today the dashboard shows one pulsing block; the page viewer adds a
"Loading page N" line under the old page, which shifts the layout; the stage history says only "Loading";
Library, Topics, Papers, the subject header and the paper page show nothing until their data arrives; and
the Upload button only greys out.

## Goals

- **Sign out.** A "Sign out" button in the top bar next to the email (icon and text). In production it goes to
  `/cdn-cgi/access/logout`, Cloudflare Access's documented logout address, which revokes the Access session
  (across all Access applications, per Cloudflare's session-management docs; this account has one); the next visit asks to sign in again (the Google account in the browser stays signed
  in, so signing back in is one click). In a dev build it clears the stored dev user and shows the dev sign-in.
  No backend change.
- **Loading states, one treatment everywhere.**
  - Placeholders shaped like what is coming, with a soft shimmer: the dashboard (four tiles, three paper rows,
    two subject cards), the Library, Topics and Papers tables (three rows), the subject header (a title bar
    and a counts bar), the paper page (a title and two question cards), the stage history (three lines).
  - Page viewer: the current image stays, dimmed, with a small spinner and "Loading page N" over its corner;
    the very first page shows a page-shaped placeholder. Nothing moves when the next page arrives.
  - Upload reads "Uploading..." with a spinner while sending; Create subject reads "Creating..." and is
    disabled while sending, which also stops a double click making two subjects.
  - Each placeholder is announced once to assistive tech (`role="status"` with hidden text such as "Loading
    documents"); the shimmer is decoration.
- **Animations** (as agreed on 2026-12-06):
  - page content fades in and rises a few pixels (about 200 ms) when a page opens;
  - on the dashboard's first load the count tiles count up from 0 (about 600 ms), and recent papers and
    subject cards appear in a quick stagger;
  - cards and table rows lift slightly with a soft shadow on hover; buttons press in slightly;
  - the viewer's panel, window and bar fade and scale in (about 150 ms).
- **The background grid.** The page background's line grid (`index.html`) places each dot by its top-left
  corner, so the dots sit about 3 px below and right of the line crossings: each dot is offset by half its
  size so it is centred on its crossing, and the grid's motion stops under reduced motion.
- **Colours that render nothing.** Classes such as `border-warm`, `bg-warm/30` and `hover:bg-warm/40` produce no
  CSS (the theme's `warm` has shades only) and are replaced by defined shades (`border-warm-border`,
  `bg-warm-100`, `hover:bg-warm-100`), the deferred minor from the last two reviews.

## Non-goals

- Sliding page transitions, confetti, a loading splash screen, dark mode.
- Pulsing status labels (dropped by the instructor on 2026-12-07).
- Signing out of Google itself, or of every Access application (`<team>.cloudflareaccess.com/cdn-cgi/access/logout`).
- New loading behaviour on the server.

## Anti-goals

- Motion for anyone whose system asks for reduced motion: every animation and the shimmer switch off, and the
  count-up shows the final number at once.
- A placeholder that never goes away: each one is replaced by the content, an empty state, or the error.
- Animations that delay what a person can do: nothing waits for an animation to finish.

## Constraints

- No new dependencies: Tailwind's transitions and `motion-safe:` / `motion-reduce:` variants, keyframes added
  to the Tailwind config in `index.html`, a small `CountUp` component, `Skeleton` and `Spinner` components
  (`Loader2` from `lucide-react`).
- The faculty frontend rules: no emojis, errors through `ErrorNotice`, every action a button with text, labels
  on inputs, the existing colours and fonts.

## Approaches

One sensible way for each part; the animations were chosen with the instructor on 2026-12-06. Sign out could
also call a server route, but the API keeps no session (Access does), so the client goes straight to Access's
logout address.

## Left to the builder

- Exact durations, easing and shimmer colours within the limits above.
- How the page change detects "a page opened" (keyed on the route).
- The navigation seam that makes the production sign-out testable (jsdom cannot navigate).

## Acceptance

- Tests: Sign out goes to `/cdn-cgi/access/logout` in a production build and clears the dev user and shows the
  dev sign-in in a dev build; each page shows its placeholder while loading and not after; the viewer keeps
  the image and shows the overlay while the next page loads; Upload shows "Uploading..." and Create subject is
  disabled while sending; `CountUp` reaches its value and shows it at once under reduced motion; no class
  that produces no CSS remains in `frontend/components/faculty/` (a test scanning for bare `warm`).
- On the deployed site the instructor signs out and back in, and sees the new loading states and motion.
