"""Fetch and normalize the 12 representative external data sources."""

from .css_colors import CSS_NAMED_COLORS
from .decline_baselines import NA_TOKENS, PROMPT_INJECTIONS

__all__ = [
    "CSS_NAMED_COLORS",
    "NA_TOKENS",
    "PROMPT_INJECTIONS",
]
