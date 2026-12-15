"""GERSNIS Tiny Analyst v0.1 — deterministic, human-in-the-loop data cleaning.

No LLM, no ML, no external API: only transparent, rule-based pandas operations.
The original data is never modified.
"""

from .cleaner import AutoCleaner, Preview
from .models import CleaningPlan, Issue, PlanStep, Profile, __version__
from .report import Report

__all__ = [
    "AutoCleaner",
    "Preview",
    "CleaningPlan",
    "Issue",
    "PlanStep",
    "Profile",
    "Report",
    "__version__",
]
