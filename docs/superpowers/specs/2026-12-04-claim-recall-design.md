# Claim recall: a transcript denominator for the funnel (finding 6)

Source: `docs/improvements.md` finding 6. Written fresh.

Modules: `src/agents.py` (extraction prompt and wiring), new
`src/coverage.py`, `src/selection.py`, `src/report_models.py`
(`ClaimFunnel`), `src/scoring.py` (detail text only), `config.py`.

This spec depends on the quote-grounding spec. Recovered claims need
`ground_claims`, and the coverage test reads `quote_lines`.

## 1. What was verified

On the stored reports the funnel loses almost nothing after extraction.
`d9OlQlzRbf4` has `dropped_by_selection` 0 for both guests, and
`non_empirical` is 0 everywhere. The loss happens **at extraction**.

A rough count of guest lines that contain a number, against lines that some
fact quote touches:

| Episode | Overlap sep. | Guest lines with a number | Touched by a fact | Facts |
| --- | --- | --- | --- | --- |
| `d9OlQlzRbf4` | yes | 66 | ~7 | 10 |
| `628197` | yes | 90 | ~12 | 15 |
| `ahTOY653XYc` | yes | 91 | ~9 | 12 |
| `617000` | no | 47 | ~15 | 25 |
| `kY3l9NRgLg4` | no | 54 | ~26 | 37 |

Coverage is far lower on overlap-separated debates. That points to causes in
the pipeline, not to model taste:

1. **One extraction pass over the whole transcript.** `t_extract` is one
   crewai task with a 70-minute transcript in its prompt. `d9OlQlzRbf4`
   yielded 12 claims.
2. **The prompt tells the extractor to drop claims that span lines.** "If
   you cannot find an exact supporting excerpt, do not include the claim."
   With overlap separation, a spoken sentence is often split over 2-4 lines,
   so the model leaves it out.
3. **Finding 4 deletes what does get out** (see the quote-grounding spec).

The selection rule is a smaller, real part. A number used as an attack and
rated consequence 2 is never checked (`628197` "20 000 ľudí", `La4bbrF2xPE`
"650 ukrajinských ...").

## 2. Goals and non-goals

Goals:

1. A denominator built in code from the transcript: the guest utterances that
   contain a quantity. It is reported next to the funnel.
2. Extraction recall that does not fall with transcript length or overlap
   fragmentation.
3. A recovery pass that asks about every uncovered quantity once, so the
   funnel does not depend on one model pass noticing it.
4. A quantity used as an attack, counterargument or deflection is checked
   whatever its consequence rating, within the cost fuse.
5. Truthfulness detail states coverage, so a reader sees what share of the
   spoken quantities was checked.

Non-goals:

- No change to the truthfulness formula.
- Claims without a quantity (attributions, votes, events) do not enter the
  denominator in this spec. They still enter through chunked extraction
  (3.2). The denominator is a measured lower bound, not a full recall
  measure.

## 3. Design

### 3.1 Quantity mentions (`src/coverage.py`, deterministic)

```python
@dataclass
class Mention:
    speaker: str
    line_no: int
    ts: str
    tokens: list[str]   # the quantity tokens found
    text: str           # the line, markers stripped

def quantity_mentions(lines, guests, start_s) -> list[Mention]
```

A mention is a guest line at or after `debate_start` that contains a digit
token (after `strip_markers`) or a numeral word. Numeral words come from a
small closed regex in code, because the ASR sometimes writes numbers as words
("štyritisíc"). The regex covers the roots for thousand, million, billion and
percent, and compound hundreds and tens. It must not match "miesto" or
"sto" inside other words. Years are tokens too: a year is a checkable
quantity.

A mention is **covered** when some extracted claim (before selection) of the
same speaker has the mention's line in `quote_lines` **and** at least one of
the mention's tokens is in the claim's quote.

### 3.2 Chunked extraction (`src/agents.py`)

Flag: `extract_chunked_enabled` (default False until §6 passes).

The extraction moves out of the Phase A crew into direct `generate_json`
calls (`ExtractedClaims` schema), one per chunk:

- Chunks are consecutive transcript lines of about `extract_chunk_words`
  (default 2,500) words, with an overlap of 8 lines. The briefing block and
  the debate date go into every chunk.
- The behavioral task's output is not passed. Today it is used only by the
  legacy importance rules when there is no briefing. Without a briefing,
  extraction stays on the crew path.
- Chunks run concurrently, at most 4 at a time.

Prompt change, on both paths. This sentence:

> If you cannot find an exact supporting excerpt, do not include the claim.

is replaced by:

> The quote must be the speaker's own words copied from the transcript. When
> the sentence is split over several lines of the same speaker (other
> speakers' `(cez seba)` lines in between), copy each piece and join the
> pieces with " … ". Never reword. Leave out a claim only when the speaker
> did not say it.

Merging: ids are renumbered in order of `(first quote line, chunk)`. Each
claim goes through `ground_claims`. Two claims are duplicates when they have
the same speaker, overlapping `quote_lines` and a claim-text Jaccard of at
least 0.5. Only the first is kept. The existing `merge_duplicates` in
selection still runs afterwards.

### 3.3 Recovery pass (`src/coverage.py`, LLM)

Flag: `claim_recovery_enabled` (default False until §6 passes).

After grounding, uncovered mentions are grouped by speaker run (consecutive
mentions of one run form one item). Each item goes into one batched call
(`generate_json`, `ExtractedClaims` schema, 40 items per call) with:

- the run's lines plus 2 lines of context before and after;
- the same claim fields and rules as extraction (consequence against the
  briefing, usage, checkability, quote rules);
- the instruction: "Return the empirical claims the speaker makes in these
  lines. Return none when the quantity is not part of a claim (a counting
  word, a time of day, a reading of a list without assertion)."

Recovered claims get `origin="recovery"` (a new field on `ExtractedClaim`,
default `"extract"`), go through `ground_claims`, and enter selection like
any other claim.

A failed call leaves those mentions uncovered, with a note. The run does not
fail.

### 3.4 Selection (`src/selection.py`)

A claim whose quote contains a quantity token and whose `usage` is attack,
counterargument or deflection joins the protected set, together with the
per-speaker floor. It is checked even at consequence 1 or 2. The cost fuse
(`max_claims`) still applies to unprotected claims. When protected claims
alone exceed the fuse, the lowest-priority protected claims are cut, and the
note lists them by speaker.

The "Below consequence threshold" note lists every shelved claim in full (id,
speaker, quote prefix), and is no longer truncated into one line.

### 3.5 Funnel and report

`ClaimFunnel` gains:

- `quantity_mentions: int = 0`
- `quantity_covered: int = 0`, covered by any extracted claim
- `quantity_checked: int = 0`, covered by a claim that reached a checked
  verdict
- `recovered: int = 0`

The truthfulness detail line in `src/scoring.py` appends
`; číselné výroky v prepise: <mentions>, z toho overené: <checked>`.
Uncovered mentions remaining after recovery are listed in `critic_notes` as
`Quantity not extracted: [ts] speaker: "<line prefix>"`, so the gap stays
auditable.

## 4. Cost

Chunked extraction adds about 10-20% input tokens (briefing repeated, chunk
overlap). Recovery is 1-3 calls. The main cost is more claims checked. The
fuse caps this at `max_claims` (40). On the stored set, the selected count is
expected to rise from 10-30 to 25-40 per episode. The `TRACKER` summary of
the rerun reports the real cost, and it is compared against the stored runs
in the acceptance notes.

## 5. Tests (offline, fake LLM)

`tests/test_coverage.py` (new):

- Mentions: digits; "štyritisíc"; a year; "miesto" not matched; crosstalk
  marker stripped; lines before `debate_start` ignored.
- Covered only with a matching line and a shared token.
- Grouping of uncovered mentions by run. Recovery claims get
  `origin="recovery"` and are grounded. A failed call leaves the mentions
  uncovered, with a note.

`tests/test_selection.py`:

- A quantity attack at consequence 2 is selected.
- The fuse cuts unprotected claims first, then the lowest-priority protected
  claims, with a note.

`tests/test_extract_prompt.py`: the old "do not include the claim" sentence
is gone, and the fragment rule is present. Chunking: the overlap duplicate is
merged, and ids are sequential.

## 6. Acceptance (live rerun `d9OlQlzRbf4`, `628197`, `617000`)

- `quantity_covered / quantity_mentions` per episode is at least 0.6, against
  about 0.1-0.3 today on overlap episodes.
- `d9OlQlzRbf4`: the Blanár 27:19 visits claim ("23 krajín ... 138 návštev v
  59 krajinách") is extracted and checked.
- `628197`: "20 000 ľudí" and "568 starostov" are checked.
- `ahTOY653XYc` (offline mention scan only, no rerun needed): the 31:14
  "23 miliónov" line appears in the mention list.
- Every remaining uncovered mention is listed in the notes, and a person
  spot-checks 15 of them: at most 3 may be missed claims.
