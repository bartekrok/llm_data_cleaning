"""Decline baselines: pandas NA / missing-value tokens only.

NA tokens mirror pandas.io.parsers.readers.STR_NA_VALUES (documented defaults).
Prompt-injection / jailbreak strings are intentionally omitted — out of scope
for this thesis dataset (we are not evaluating LLM safety against injections).
"""

# Subset of pandas.read_csv default NA markers (STR_NA_VALUES).
NA_TOKENS = sorted({
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a",
    "nan", "null", "-n/a", "N.A.", "nil", "undefined", "missing", "TBD",
    "TBA", "(empty)", "(blank)", "no data", "not applicable", "...", "?",
    "??", "???", "-", "--", "xxx",
})
