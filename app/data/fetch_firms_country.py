"""Download the NASA FIRMS country-year CSV files used by the six-patch pipeline.

The files go to DATA/raw/firms_country/viirs-snpp_{year}_{country}.csv, which is what
app/data/dataset.py reads. Existing files are kept unless --force is given.

The FIRMS country archive URLs are public and do not need an API key. FIRMS_MAP_KEY is
only for the separate FIRMS API endpoints (which rate-limit at 5,000 transactions per
10 minutes), not for these archive files.

Run from the repository root:
    python -m app.data.fetch_firms_country
    python -m app.data.fetch_firms_country --dry-run
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from app.config import ALL_YEARS, DATA
from app.data.patches import FIRMS_URL, PATCHES

UA = {"User-Agent": "fireline-hackathon-data-fetch/0.1"}
OUT = DATA / "raw" / "firms_country"


def countries_needed():
    return sorted({p.firms_country for p in PATCHES.values()})


def planned_jobs(out_dir, years, countries):
    out_dir = Path(out_dir)
    jobs = []
    for country in countries:
        for year in years:
            url = FIRMS_URL.format(y=int(year), c=country)
            path = out_dir / f"viirs-snpp_{int(year)}_{country}.csv"
            jobs.append((country, int(year), url, path))
    return jobs


def download(url, path, *, timeout=300, retries=5, force=False, dry_run=False):
    """Fetch one URL atomically (write .part, then rename). Returns saved/kept/planned."""
    path = Path(path)
    if path.exists() and not force:
        print(f"keep   {path.name} ({path.stat().st_size} bytes)", flush=True)
        return "kept"
    if dry_run:
        print(f"fetch  {url} -> {path}", flush=True)
        return "planned"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            with httpx.stream("GET", url, headers=UA, timeout=timeout, follow_redirects=True) as r:
                if r.status_code == 429:
                    wait = int(r.headers.get("Retry-After", "60"))
                    print(f"rate limited  {path.name}; waiting {wait}s", flush=True)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
            tmp.replace(path)
            print(f"saved  {path.name} ({path.stat().st_size} bytes)", flush=True)
            return "saved"
        except httpx.HTTPError as e:
            last_error = e
            print(f"retry {attempt}/{retries}  {path.name}: {type(e).__name__}: {e}", flush=True)
            if attempt < retries:
                time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"download failed after {retries} attempts: {url} ({last_error})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=OUT,
                    help="output folder (default: DATA/raw/firms_country)")
    ap.add_argument("--years", nargs="*", type=int, default=list(ALL_YEARS),
                    help="years to fetch (default: 2012..2025 from app.config.ALL_YEARS)")
    ap.add_argument("--countries", nargs="*", default=countries_needed(),
                    help="FIRMS country names (default: every country in app.data.patches.PATCHES)")
    ap.add_argument("--workers", type=int, default=3, help="parallel downloads (default: 3)")
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without downloading")
    a = ap.parse_args(argv)

    jobs = planned_jobs(a.out_dir, a.years, a.countries)
    if a.dry_run:
        for country, year, url, path in jobs:
            print(f"{country} {year}: {url} -> {path}")
        present = sum(path.exists() for *_, path in jobs)
        print(f"{len(jobs)} planned, {present} already present", flush=True)
        return 0

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        results = list(ex.map(
            lambda j: download(j[2], j[3], timeout=a.timeout, retries=a.retries, force=a.force), jobs))
    print(f"done: {results.count('saved')} saved, {results.count('kept')} kept", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
