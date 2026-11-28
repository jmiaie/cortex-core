"""Bandit policy persistence.

`LearnedGate` (and its embedded `EpsilonGreedyBandit`) accumulate state across
recall calls. Without persistence, that state is lost on every restart and
the bandit has to re-explore from scratch. This module saves/loads the
policy as JSON — small, human-inspectable, version-compatible.

For deployments expecting heavy traffic, a database-backed store with periodic
flush is the right next step; the same `save`/`load` shape will fit behind it.
"""
from __future__ import annotations

import json
from pathlib import Path
from threading import Lock

from .learn.bandit import EpsilonGreedyBandit
from .learn.gate import LearnedGate


_VERSION = 1


def save_bandit(bandit: EpsilonGreedyBandit, path: str | Path) -> None:
    """Atomically write the bandit's Q-table to `path`. Creates parents."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": _VERSION, "bandit": bandit.to_dict()}
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(p)


def load_bandit(path: str | Path) -> EpsilonGreedyBandit:
    """Load a previously-saved bandit. Returns a fresh one if the file is
    absent — convenient for "load if exists, else start clean" flows."""
    p = Path(path)
    if not p.exists():
        return EpsilonGreedyBandit()
    payload = json.loads(p.read_text(encoding="utf-8"))
    if payload.get("version") != _VERSION:
        raise ValueError(f"unsupported bandit policy version: {payload.get('version')}")
    return EpsilonGreedyBandit.from_dict(payload["bandit"])


class PersistentLearnedGate:
    """LearnedGate wrapper that flushes the bandit policy to disk every N
    `observe` calls. Wrap any LearnedGate with this; the disk write happens
    inline (small) — for high QPS, prefer a background flusher.
    """

    def __init__(self, gate: LearnedGate, path: str | Path,
                 flush_every: int = 50):
        self.gate = gate
        self.path = Path(path)
        self.flush_every = flush_every
        self._pending = 0
        self._lock = Lock()

    # Mirror the Gate-compatible surface.
    @property
    def competence(self) -> dict:
        return self.gate.competence

    @property
    def config(self):
        return self.gate.config

    def plan(self, *args, **kwargs):
        return self.gate.plan(*args, **kwargs)

    def should_escalate(self, *args, **kwargs) -> bool:
        return self.gate.should_escalate(*args, **kwargs)

    def last_action(self, *args, **kwargs):
        return self.gate.last_action(*args, **kwargs)

    def observe(self, intent: str, available: list[str], action: str,
                reward: float) -> None:
        self.gate.observe(intent, available, action, reward)
        with self._lock:
            self._pending += 1
            if self._pending >= self.flush_every:
                save_bandit(self.gate.bandit, self.path)
                self._pending = 0

    def flush(self) -> None:
        with self._lock:
            save_bandit(self.gate.bandit, self.path)
            self._pending = 0
