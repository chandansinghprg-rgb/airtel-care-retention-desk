"""Part A, Task 2: Ingest tickets from the paginated, rate-limited mock API."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI


def _get_page_with_retry(api, page, per_page, headers, sleep, stats):
    """Request one page with Retry-After / exponential backoff; never retry 400 or 401."""
    consecutive_failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout as exc:
            stats["timeouts"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError(f"Page {page} failed after 5 consecutive failures: {exc}") from exc
            wait = 2 ** (consecutive_failures - 1)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError(f"API request failed with HTTP status {resp.status_code}")

        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError(f"Page {page} rate-limited 5 consecutive times")
            retry_after = resp.headers.get("Retry-After")
            wait = int(retry_after) if retry_after is not None else 2 ** (consecutive_failures - 1)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        if not resp.ok:
            raise RuntimeError(f"API request failed with HTTP status {resp.status_code}")

        return resp.json()


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch all ticket pages from api, deduplicate by ticket_id (keep first), and return (rows, stats)."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }
    raw_rows = []
    page = 1
    while True:
        batch = _get_page_with_retry(api, page, per_page, headers, sleep, stats)
        if not batch:
            break
        stats["pages_with_data"] += 1
        raw_rows.extend(batch)
        page += 1

    stats["raw_rows_fetched"] = len(raw_rows)
    seen = set()
    rows = []
    for row in raw_rows:
        tid = row["ticket_id"]
        if tid in seen:
            continue
        seen.add(tid)
        rows.append(row)

    stats["unique_tickets"] = len(rows)
    stats["duplicates_removed"] = len(raw_rows) - len(rows)
    return rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    # Probe error handling with a fresh MockTicketAPI and no Authorization header
    auth_api = MockTicketAPI()
    probe_stats = {
        "api_calls": 0,
        "timeouts": 0,
        "rate_limited_429": 0,
        "simulated_wait_seconds": 0,
    }
    auth_status = None
    try:
        _get_page_with_retry(auth_api, page=1, per_page=50, headers={}, sleep=lambda s: None, stats=probe_stats)
    except RuntimeError as exc:
        if "401" in str(exc):
            auth_status = 401
        elif "400" in str(exc):
            auth_status = 400
        else:
            raise

    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_api.calls > 1

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    return rows, stats


if __name__ == "__main__":
    main()
