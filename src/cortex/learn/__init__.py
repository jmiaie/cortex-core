"""Learned routing: contextual bandit over (intent, brain set) → plan.

The rule-based Gate is the default; LearnedGate wraps it and overrides when
the bandit has enough observations for a given state. Bootstrap on
`cortex.bench.training.train_bandit`, then deploy with telemetry persistence
to keep learning in production.
"""
from .bandit import EpsilonGreedyBandit
from .gate import LearnedGate, action_for_plan

__all__ = ["EpsilonGreedyBandit", "LearnedGate", "action_for_plan"]
