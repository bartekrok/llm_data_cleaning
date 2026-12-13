"""Dataset-native scope vs suggest partitions with explicit provenance rules."""

from __future__ import annotations


def partition_same_source_inventory(
    inventory: list[str],
    *,
    scope_n: int,
    source: str,
    rule: str,
) -> tuple[list[str], list[str], dict]:
    """Split one inventory into scope + suggest (remainder).

    Sort is case-insensitive and stable so the split is auditable:
    scope = first ``scope_n`` of the sorted inventory; suggest = the rest
    of the *same* source list (never invented entities).
    """
    ordered = sorted({x.strip() for x in inventory if x and x.strip()}, key=str.lower)
    if scope_n <= 0 or scope_n >= len(ordered):
        raise ValueError(
            f"scope_n={scope_n} invalid for inventory size {len(ordered)} ({source})"
        )
    scope = ordered[:scope_n]
    suggest = ordered[scope_n:]
    policy = {
        "kind": "same_source_holdout",
        "source": source,
        "rule": rule,
        "scope_n": len(scope),
        "suggest_n": len(suggest),
        "inventory_n": len(ordered),
        "ordering": "case_insensitive_alphabetical",
    }
    return scope, suggest, policy


def cross_source_suggest_policy(
    *,
    scope_source: str,
    suggest_source: str,
    rule: str,
    scope_n: int,
    suggest_n: int,
) -> dict:
    """Policy when suggest entities come from a different file of the same domain."""
    return {
        "kind": "cross_source_same_domain",
        "scope_source": scope_source,
        "suggest_source": suggest_source,
        "rule": rule,
        "scope_n": scope_n,
        "suggest_n": suggest_n,
    }
