# Browser end-to-end checks

Headless-browser scripts that drive the real CORA stack (backend, Next.js UI,
ConfidentialMind gateway). They are **not** collected by `pytest` (no `test_`
prefix): each run makes real model calls and takes several minutes.

## Prerequisites
- Backend running on `http://127.0.0.1:8000` (`uv run python main.py`).
- Frontend dev server on `http://localhost:3000` (`cd frontend && npm run dev`).
- Guest access enabled in `.env` (the scripts never sign in).
- Playwright's Chromium: `uv run --with playwright python -m playwright install chromium`.

## Scripts
| Script | What it covers |
|---|---|
| `e2e_all.py` | Full pass: model selection (A*), streaming text (B*), chain of thought (C*), write-request safety (D1). Writes `e2e_results.json` and screenshots to the current directory. |
| `e2e_retest.py` | Targeted re-checks (unknown model → 422, reveal sampling, cancel during reveal, Critic attribution). |
| `fix_verify.py` | Verifies the fixes for D-1/D-2/D-3 from `REPORT-2026-10-10.md`. |

Run from the repository root, e.g.

```bash
uv run --with playwright,reportlab python tests/e2e/e2e_all.py
```

`reportlab` is only needed by `e2e_all.py` (it generates the sample PDF for the
upload scenario at runtime).
