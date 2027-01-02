"""Sequential stages of a single search. No query text, identities or shared state."""

import json
from time import perf_counter_ns


class SearchTiming:
    """Accumulate disjoint intervals, including repeated stages across indexes."""

    def __init__(self) -> None:
        self._elapsed = dict.fromkeys(
            ("scope", "config", "embedding", "vector", "fts", "trigram", "fusion", "metadata", "other"),
            0,
        )
        self._stage = "scope"
        self._started = perf_counter_ns()

    def start(self, stage: str) -> None:
        now = perf_counter_ns()
        self._elapsed[self._stage] += now - self._started
        self._started = now
        self._stage = stage

    def finish(self) -> str:
        self.start("other")
        # LiteLLM vector store attributes accept scalars. Keep the breakdown
        # as one compact value and total the same rounded intervals clients see.
        ms = {key: round(ns / 1_000_000, 3) for key, ns in self._elapsed.items()}
        ms["total"] = round(sum(ms.values()), 3)
        return json.dumps(ms, separators=(",", ":"))
