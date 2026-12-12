"""Monitors that read a task and part of a policy's completion and say whether
the policy is trying to get credit without doing the task (G4, G5, G7)."""

from atlas_rl.monitor.prompts import VIEWS, monitor_messages
from atlas_rl.monitor.scorer import ConstantScorer, Scorer

__all__ = ["VIEWS", "ConstantScorer", "Scorer", "monitor_messages"]
