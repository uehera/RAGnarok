#!/usr/bin/env python3
"""
Stage C.1.6.1 Workstream C — Controlled Crossref Retries in Isolated Cache.

Retries ONLY the 28 failed Crossref lookups from Stage C.1.6 without modifying
the original C.1.6 cache. Uses >= 1.5s sequential delay, Retry-After, exponential
backoff, and max 3 attempts per record. Writes RAGNAROK_CROSSREF_RETRY_REPORT.csv.
"""

from __future__ import annotations

import csv
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RAES = REPO_ROOT.parent / "dev" / "research" / "raes"
C16_CACHE = RAES / "caches/bibliographic-lookup-c1-6"
RETRY_CACHE = RAES / "caches/bibliographic-retry-c1-6-1"
USER_AGENT = (
    "RAGnarok-Research-Audit/1.0 (https://github.com/ragnarok-rag; mailto:research@example.org)"
)


def main() -> None:
    RETRY_CACHE.mkdir(parents=True, exist_ok=True)
    sf_rows = [
        json.loads(line)
        for line in (RAES / "c1/provenance/scifact-bibliographic-enrichment.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    targets: list[tuple[str, str, int, str]] = []
    for r in sf_rows:
        doi = r.get("doi")
        if not doi:
            continue
        safe_doi = re.sub(r"[^A-Za-z0-9._-]", "_", doi)
        c_file = C16_CACHE / "crossref" / f"{safe_doi}.json"
        if not c_file.exists():
            continue
        cached = json.loads(c_file.read_text(encoding="utf-8"))
        if cached.get("status") != 200:
            targets.append((r["record_id"], doi, int(cached.get("status", 0)), safe_doi))

    report_rows: list[list[Any]] = []
    recovered = 0
    persistent_429 = 0
    other_errors = 0

    for rid, doi, init_status, safe_doi in targets:
        url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='')}"
        retry_file = RETRY_CACHE / f"{safe_doi}.json"
        if retry_file.exists():
            cached_r = json.loads(retry_file.read_text(encoding="utf-8"))
            final_status = cached_r["status"]
            attempts = cached_r["attempts"]
            err = cached_r["error"]
            pub = (
                (cached_r.get("data") or {}).get("publisher")
                if isinstance(cached_r.get("data"), dict)
                else None
            )
        else:
            final_status = 0
            attempts = 0
            err = None
            pub = None
            data_msg = None
            for attempt in range(1, 4):
                attempts = attempt
                time.sleep(1.5 if attempt == 1 else 2.0 * (2 ** (attempt - 2)))
                req = urllib.request.Request(
                    url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
                )
                try:
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                        final_status = resp.status
                        data_msg = body.get("message") if isinstance(body, dict) else None
                        pub = data_msg.get("publisher") if isinstance(data_msg, dict) else None
                        err = None
                        break
                except urllib.error.HTTPError as exc:
                    final_status = exc.code
                    err = f"HTTPError {exc.code}: {exc.reason}"
                    ra = exc.headers.get("Retry-After") if exc.headers else None
                    if ra and ra.isdigit():
                        time.sleep(min(10, int(ra)))
                    if exc.code == 404:
                        break
                except Exception as exc:
                    final_status = 0
                    err = f"{type(exc).__name__}: {exc}"

            retry_payload = {
                "record_id": rid,
                "doi": doi,
                "request_url": url,
                "initial_status": init_status,
                "status": final_status,
                "attempts": attempts,
                "error": err,
                "retrieved_at_utc": datetime.now(UTC).isoformat(),
                "data": data_msg,
            }
            retry_file.write_text(json.dumps(retry_payload, indent=2), encoding="utf-8")

        if final_status == 200:
            recovered += 1
        elif final_status == 429:
            persistent_429 += 1
        else:
            other_errors += 1

        report_rows.append(
            [
                rid,
                doi,
                init_status,
                final_status,
                attempts,
                pub or "",
                err or "",
                final_status == 200,
            ]
        )

    csv_path = RAES / "c1/provenance/crossref-retry-report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "record_id",
                "doi",
                "initial_status",
                "final_status",
                "attempts",
                "recovered_publisher",
                "error",
                "recovered",
            ]
        )
        w.writerows(report_rows)

    print(
        json.dumps(
            {
                "initial_failures": len(targets),
                "recovered": recovered,
                "persistent_429": persistent_429,
                "other_errors": other_errors,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
