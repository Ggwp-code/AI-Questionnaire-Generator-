# Tribunal faculty frontend

React app for faculty: subjects, library, topics, templates, papers, review, approval and export.
It talks to the Tribunal backend under the same-origin path prefix `/api`.

## Development

1. Start the backend (see `backend/README.md` for the environment variables), with the dev sign-in enabled:

       cd backend
       AUTH_MODE=dev tribunal serve      # API on port 8000
       AUTH_MODE=dev tribunal worker     # OCR and generation jobs, in a second terminal

2. Start the frontend with the dev sign-in:

       cd frontend
       npm install
       VITE_AUTH_MODE=dev npm run dev    # http://localhost:3000

`vite.config.ts` proxies `/api` to `http://localhost:8000`, so the app and the API share one origin.
The dev sign-in (an email sent as `X-Dev-User`) exists only when `VITE_AUTH_MODE=dev`; any other
build never shows it and never sends that header.

## Tests and build

    npm test            # vitest
    npm run typecheck
    npm run build       # writes dist/, which the gateway Worker serves

## Navigation

The old question-bank screens (`components/*Module*.tsx`, `services/api.ts`,
`services/questionBank.ts`) are no longer in the navigation or imported by the app shell.
