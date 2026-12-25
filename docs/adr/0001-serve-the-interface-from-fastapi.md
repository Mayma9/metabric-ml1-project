# ADR 1: FastAPI serves the built React interface

**Status:** accepted | **Date:** 2026-12-25 | **Issue:** #16

## Context

The interface is written in React, so it must be compiled before a browser can read it. The project is graded and shown on one computer, and whoever runs it already needs Python for the model. Asking them to install Node.js too adds one more thing that can fail on the day of the defense.

## Decision

The built interface (`frontend/dist`, about 500 kB) is committed. FastAPI serves it at `/` when the folder exists. `python -m src.api` starts everything.

## Options considered

| Option | For | Against |
|---|---|---|
| **A. FastAPI serves the built files** (chosen) | One command, one address, no Node.js, no CORS in use | Built files in Git; they must be rebuilt after a change |
| B. Two servers (Vite + FastAPI) | Nothing built in Git | Node.js and two terminals needed for the demo |
| C. Docker image that builds and serves | Same environment everywhere | Docker is not used in this project; heavy for one page |
| D. Streamlit, all in Python | Less code | The project asks for React |

## Consequences

- `npm run dev` stays available for development, which is why the API still accepts requests from port 5173.
- After a change in `frontend/src`, `npm run build` must be run and `dist/` committed. Nothing checks this automatically.
- To put the interface on the Internet, the build should move to GitHub Actions, and `dist/` should leave Git.
