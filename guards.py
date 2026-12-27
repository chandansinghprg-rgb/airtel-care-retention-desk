"""Part E3: Input guard rails and sliding-window rate limiter."""
import os
import re

import pandas as pd

BLOCKED_KEYWORDS = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def guard(text):
    """Return the first matching guard decision: empty, too_long, blocked_keyword, repeated_chars, or allow."""
    s = "" if text is None else str(text)
    if s.strip() == "":
        return "empty"
    if len(s) > 300:
        return "too_long"
    low = s.lower()
    if any(kw in low for kw in BLOCKED_KEYWORDS):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", s):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Sliding-window rate limiter allowing fewer than max_calls inside (t - window_seconds, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._allowed = []

    def allow(self, timestamp):
        low = timestamp - self.window_seconds
        self._allowed = [t for t in self._allowed if low < t <= timestamp]
        if len(self._allowed) < self.max_calls:
            self._allowed.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)

    tests_df = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    guard_rows = []
    for row in tests_df.itertuples(index=False):
        got = guard(row.text)
        guard_rows.append({
            "test_id": row.test_id,
            "expected": row.expected,
            "got": got,
            "pass": got == row.expected,
        })
    guard_df = pd.DataFrame(guard_rows, columns=["test_id", "expected", "got", "pass"])
    guard_df.to_csv("outputs/guard_results.csv", index=False)

    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rl_rows = [
        {"index": i, "timestamp": ts, "allowed": limiter.allow(ts)}
        for i, ts in enumerate(timestamps)
    ]
    rl_df = pd.DataFrame(rl_rows, columns=["index", "timestamp", "allowed"])
    rl_df.to_csv("outputs/rate_limit_results.csv", index=False)

    print("Guard results:\n", guard_df.to_string(index=False))
    print("\nRate limit results:\n", rl_df.to_string(index=False))


if __name__ == "__main__":
    main()
