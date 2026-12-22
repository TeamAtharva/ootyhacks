# Risks

| Risk | Impact | Response |
|---|---|---|
| Data download is slow or blocked | Everything slips | Small region and date range; fall back to a public sample set |
| FIRMS gives only fire points, no "no fire" rows | Misleading model | Sample non-fire cells and days; state how in the data card |
| Few fires in our region | Weak model | Train on a wider area, report it as a limitation |
| Leakage from random splits | Inflated scores | Split by time |
| Simulator is not validated | Judges distrust it | Compare with a past fire; show the error |
| Scope too big | Nothing works end to end | Thin end-to-end version first |
| Claude usage limits | Work stalls | Switch accounts, use DeepSeek |
| Exact submission time unknown (team says Tuesday night, 22 Dec) | Missed submission | Keep the repo submittable from Mon 21 Dec midnight; submit early on Tuesday if possible |
| Secret mission forces a rewrite | Lost hours | Swappable stages, tagged commit `pre-final` by Mon 21 Dec midnight |
| Key leaked to Git | Security problem | `.env` git-ignored; check the diff before pushing |
| Fatigue overnight | Bad bugs | Rest in turns |
