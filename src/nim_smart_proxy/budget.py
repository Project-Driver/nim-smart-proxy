"""Multi-model fallback pool + circuit-breaker router.

Tracks per-model EWMA latency, automatic 429/5xx quarantine with cooldown
recovery, and a virtual model alias ``auto`` that picks the lowest-latency
healthy NIM model with shared-RPM headroom, falling back cleanly to Ollama.

All backends share a single rolling-60-second completions cap (default 40 RPM).
Nothing here logs API keys, hostnames beyond the configured backends, or any
prompt text.
"""

from __future__ import annotations

import heapq
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

# Default ordered fallback list (modern NIM models first, then local Ollama).
DEFAULT_NIM_MODELS = (
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
)
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:14b"
AUTO_ALIAS = "auto"

# EWMA alpha for latency smoothing (0..1). Higher = react faster to changes.
EWMA_ALPHA = 0.3

# Circuit-breaker thresholds.
QUARANTINE_MIN_SECONDS = 5.0
QUARANTINE_MAX_SECONDS = 300.0
# A model is quarantined after this many consecutive failures.
FAILURES_TO_QUARANTINE = 2


class BudgetExceeded(Exception):
    """Raised when the shared rolling-60s total cap has no capacity left."""


@dataclass
class ModelState:
    """Per-model adaptive state inside the shared window."""

    name: str
    # rolling window of accepted completion timestamps (seconds since epoch)
    events: Deque[float] = field(default_factory=deque)
    # EWMA-smoothed latency in seconds; None means no measurement yet
    ewma_latency: Optional[float] = None
    # consecutive failure count before quarantine
    failures: int = 0
    quarantined_until: float = 0.0
    # current backoff in seconds
    backoff: float = QUARANTINE_MIN_SECONDS

    def is_quarantined(self, now: float) -> bool:
        return self.quarantined_until > now

    def events_in_window(self, now: float, window: float) -> int:
        cutoff = now - window
        while self.events and self.events[0] < cutoff:
            self.events.popleft()
        return len(self.events)

    def update_latency(self, latency: Optional[float]) -> None:
        if latency is None:
            return
        if self.ewma_latency is None:
            self.ewma_latency = latency
        else:
            self.ewma_latency = (
                EWMA_ALPHA * latency + (1.0 - EWMA_ALPHA) * self.ewma_latency
            )


class Router:
    """Thread-unsafe by design: the proxy serializes requests through one loop."""

    def __init__(
        self,
        models: List[str],
        ollama_model: str,
        shared_capacity: int = 40,
        window_seconds: float = 60.0,
    ) -> None:
        if shared_capacity <= 0:
            raise ValueError("shared_capacity must be positive")
        if not models:
            raise ValueError("at least one model required")
        self.models: Dict[str, ModelState] = {m: ModelState(m) for m in models}
        self.ollama_model = ollama_model
        self.shared_capacity = shared_capacity
        self.window_seconds = window_seconds
        self._shared_events: Deque[float] = deque()
        self._rebalance(now=time.time())

    # ------------------------------------------------------------------ internals

    def _now(self) -> float:
        return time.time()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._shared_events and self._shared_events[0] < cutoff:
            self._shared_events.popleft()
        for state in self.models.values():
            state.events_in_window(now, self.window_seconds)

    def _shared_used(self, now: float) -> int:
        self._prune(now)
        return len(self._shared_events)

    def _healthy_models(self, now: float) -> List[str]:
        return [m for m, s in self.models.items() if not s.is_quarantined(now)]

    def _fair_share(self, now: float) -> int:
        healthy = len(self._healthy_models(now))
        if healthy == 0:
            healthy = 1
        return max(1, self.shared_capacity // healthy)

    def _rebalance(self, now: float) -> None:
        fair = self._fair_share(now)
        for state in self.models.values():
            if state.is_quarantined(now):
                continue
            recent = state.events_in_window(now, self.window_seconds)
            # never let a model hoard more than its own recent history + headroom
            state.events.clear() if False else None  # no-op, keep events intact
            # capacity recomputed on demand via capacity_for

    # ------------------------------------------------------------------- public

    def capacity_for(self, model: str, now: Optional[float] = None) -> int:
        """Remaining capacity for *model* within the current window."""
        now = now if now is not None else self._now()
        self._prune(now)
        state = self.models.get(model)
        if state is None or state.is_quarantined(now):
            return 0
        room_shared = max(0, self.shared_capacity - self._shared_used(now))
        # per-model fair share headroom
        fair = self._fair_share(now)
        used = state.events_in_window(now, self.window_seconds)
        room_model = max(0, fair - used)
        return min(room_model, room_shared)

    def record(self, model: str, now: Optional[float] = None) -> None:
        """Record one accepted completion for *model*."""
        now = now if now is not None else self._now()
        self._prune(now)
        state = self.models.get(model)
        if state is None:
            raise KeyError(f"unknown model: {model}")
        if state.is_quarantined(now):
            raise BudgetExceeded(f"{model} is quarantined until {state.quarantined_until:.0f}")
        if self._shared_used(now) >= self.shared_capacity:
            raise BudgetExceeded("shared rolling cap exhausted")
        fair = self._fair_share(now)
        used = state.events_in_window(now, self.window_seconds)
        if used >= fair:
            raise BudgetExceeded(f"{model} at per-model fair share")
        state.events.append(now)
        self._shared_events.append(now)

    def observe_latency(self, model: str, latency: Optional[float], now: Optional[float] = None) -> None:
        """Update EWMA latency for *model* after a successful call."""
        now = now if now is not None else self._now()
        state = self.models.get(model)
        if state is None:
            return
        state.update_latency(latency)
        # successful call ends quarantine early and decays backoff
        if state.is_quarantined(now):
            state.quarantined_until = now
        state.failures = 0
        state.backoff = max(state.backoff / 2.0, QUARANTINE_MIN_SECONDS)

    def fail(self, model: str, status_code: Optional[int] = None, now: Optional[float] = None) -> float:
        """Record a failure for *model*; quarantine on repeated failures.

        Returns the time the model becomes eligible again.
        """
        now = now if now is not None else self._now()
        state = self.models.get(model)
        if state is None:
            raise KeyError(f"unknown model: {model}")
        state.failures += 1
        # 429 / 5xx are quota or server errors worth backing off from
        if status_code in (429, 500, 502, 503, 504) or state.failures >= FAILURES_TO_QUARANTINE:
            state.backoff = min(state.backoff * 2.0, QUARANTINE_MAX_SECONDS)
            state.quarantined_until = now + state.backoff
        return state.quarantined_until

    def pick_auto(self, now: Optional[float] = None) -> str:
        """Pick the lowest-latency healthy NIM model with RPM headroom.

        Falls back to Ollama when no NIM model has headroom or all NIM models
        are quarantined.
        """
        now = now if now is not None else self._now()
        healthy = self._healthy_models(now)

        nim_models = [m for m in healthy if m != self.ollama_model]
        candidates: List[Tuple[Optional[float], str]] = []
        for model in nim_models:
            if self.capacity_for(model, now) > 0:
                state = self.models[model]
                candidates.append((state.ewma_latency, model))

        if candidates:
            # None (unmeasured) latency sorts last; measured latency ascending.
            candidates.sort(key=lambda item: (item[0] is None, item[0] or float("inf")))
            return candidates[0][1]

        # No healthy NIM model with headroom -> fail over to Ollama.
        if self.capacity_for(self.ollama_model, now) > 0:
            return self.ollama_model

        # Everything exhausted: still return ollama_model as best effort; the
        # caller will hit BudgetExceeded if it tries to record.
        return self.ollama_model

    def resolve(self, model: str, now: Optional[float] = None) -> str:
        """Resolve *model* to a concrete backend. ``auto`` -> pick_auto()."""
        if model == AUTO_ALIAS:
            return self.pick_auto(now)
        if model not in self.models:
            raise KeyError(f"unknown model: {model}")
        return model

    def snapshot(self, now: Optional[float] = None) -> dict:
        now = now if now is not None else self._now()
        self._prune(now)
        return {
            "window_seconds": self.window_seconds,
            "shared_capacity": self.shared_capacity,
            "shared_used": self._shared_used(now),
            "auto_alias": AUTO_ALIAS,
            "ollama_model": self.ollama_model,
            "models": {
                name: {
                    "used": state.events_in_window(now, self.window_seconds),
                    "ewma_latency": state.ewma_latency,
                    "failures": state.failures,
                    "quarantined": state.is_quarantined(now),
                    "quarantined_until": state.quarantined_until,
                    "backoff": state.backoff,
                    "capacity": self.capacity_for(name, now),
                }
                for name, state in self.models.items()
            },
        }


__all__ = [
    "Router",
    "BudgetExceeded",
    "AUTO_ALIAS",
    "DEFAULT_NIM_MODELS",
    "DEFAULT_OLLAMA_MODEL",
]
