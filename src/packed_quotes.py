"""WORKAROUND — delete this module when the report producer stops packing citations.

The behavioral analyst or the critic sometimes puts several transcript
citations in one list item, joined with `` | ``::

    Label: Name [10:33]: first quote | Name [19:21]: second quote

Scoring counts list items, so a packed item counts as one incivility, one
fallacy, or one manipulation. ``split_packed_quotes`` runs in ``run_analysis``
before validation and scoring and turns each packed item into one item per
citation. The finding label (the text before the first ``Name [time]:``) is
copied onto every piece, so each item still says what the tactic or fallacy is.

A pipe is a separator only when the next piece is another ``[mm:ss]:`` or
``[h:mm:ss]:`` citation. A pipe inside one quote stays. Fact rationales keep
the `` | `` join that ``_render_subfacts`` writes on purpose. Question dodging
is not touched: ``render_dodges`` already emits one row per question, and a
pipe in a reason must not become a second dodge.

Remove this module, ``tests/test_packed_quotes.py``, and the ``run_analysis``
call together. The proper fix is the report producer emitting one citation per
list item — a prompt change on the behavioral analyst and the critic, if that
holds. Do not keep this splitter once it does.
"""

from __future__ import annotations

import re

from src.agents import AnalysisReport

# [mm:ss]: or [h:mm:ss]:, the citation shape copied from the transcript.
_CITATION = re.compile(r"\[(?:\d{1,3}:)?\d{1,2}:\d{2}\]\s*:")
# " | " whose right-hand side is another citation, not prose or a sub-fact.
_SEPARATOR = re.compile(
    r"\s\|\s(?=[^|\n]{0,160}\[(?:\d{1,3}:)?\d{1,2}:\d{2}\]\s*:)"
)
_EVIDENCE_LISTS = ("speech_tactics", "manipulation", "logical_fallacies")
_CIVILITY_LISTS = ("incivility", "fair_conduct")


def split_packed_item(text: str) -> list[str]:
    """One string per citation. A string that is not a packed citation is unchanged."""
    parts = [part.strip() for part in _SEPARATOR.split(text or "") if part.strip()]
    if len(parts) < 2 or _CITATION.search(parts[0]) is None:
        return [text]
    label = _label(parts[0])
    items = [parts[0]]
    for part in parts[1:]:
        if label and not part.startswith(label):
            part = f"{label}: {part}"
        items.append(part)
    return items


def _label(first: str) -> str:
    """The finding text before ``Name [time]:``. Empty when the item is only a citation."""
    match = _CITATION.search(first)
    if match is None:
        return ""
    prefix = first[: match.start()].rstrip()
    if ":" not in prefix:
        return ""
    label, _speaker = prefix.rsplit(":", 1)
    return label.strip()


def split_packed_quotes(report: AnalysisReport) -> int:
    """Split packed citations on the evidence lists. Returns how many items were added."""
    added = 0
    for speaker in report.behavioral_analysis.speakers:
        for attr in _EVIDENCE_LISTS:
            added += _expand(speaker, attr)
        for attr in _CIVILITY_LISTS:
            added += _expand(speaker.civility, attr)
    return added


def _expand(owner, attr: str) -> int:
    items = getattr(owner, attr)
    expanded: list[str] = []
    added = 0
    for item in items:
        pieces = split_packed_item(item)
        added += len(pieces) - 1
        expanded.extend(pieces)
    if added:
        setattr(owner, attr, expanded)
    return added
