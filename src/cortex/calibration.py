"""Confidence calibration.

The raw consensus signal is uncalibrated — it is monotonic with correctness
(higher = more independent agreement) but not a probability. A Calibrator maps
that raw signal into [0, 1] in a way that matches observed outcome rates.

Default is identity: the router warns (in docs and ROADMAP, not at runtime)
that until a Calibrator is fit on bench data, `Response.confidence` should be
read as a relative score, not a probability.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@runtime_checkable
class Calibrator(Protocol):
    def transform(self, raw: float) -> float: ...


class IdentityCalibrator:
    """No-op. WARNING: returned value is not a probability."""

    def transform(self, raw: float) -> float:
        return max(0.0, min(1.0, raw))


@dataclass
class LogisticCalibrator:
    """Sigmoid mapping: f(x) = 1 / (1 + exp(-(a*x + b))).

    Use `LogisticCalibrator.fit(samples)` to learn a/b from labeled bench
    outcomes; defaults are a deliberately gentle prior, not a fit model.
    """
    a: float = 4.0
    b: float = -2.0

    def transform(self, raw: float) -> float:
        z = self.a * raw + self.b
        # Clamp for numerical safety on extreme inputs.
        if z > 50:
            return 1.0
        if z < -50:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))

    @classmethod
    def fit(cls, samples: list[tuple[float, bool]], iterations: int = 400,
            lr: float = 0.1) -> "LogisticCalibrator":
        """Fit a/b via batch gradient descent on log-loss. `samples` is a list
        of (raw_score, correct) pairs collected from telemetry + ground truth."""
        if not samples:
            return cls()
        a, b = 1.0, 0.0
        n = len(samples)
        for _ in range(iterations):
            grad_a = grad_b = 0.0
            for x, y in samples:
                z = a * x + b
                # Numerical-safe sigmoid
                if z > 50:
                    p = 1.0
                elif z < -50:
                    p = 0.0
                else:
                    p = 1.0 / (1.0 + math.exp(-z))
                err = p - (1.0 if y else 0.0)
                grad_a += err * x
                grad_b += err
            a -= lr * grad_a / n
            b -= lr * grad_b / n
        return cls(a=a, b=b)
