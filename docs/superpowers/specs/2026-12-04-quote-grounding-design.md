# Quote grounding and accusation guard (findings 4, 3, 9)

Source: `docs/improvements.md` findings 4, 3 and 9. Written fresh; it does not
build on `docs/tier1-improvements-spec.md`.

Modules: `src/validation.py`, new `src/grounding.py`, `src/correction.py`,
`src/transcript_lines.py`, `src/agents.py` (fact and claim fields, wiring),
`src/reconcile.py`, `src/interpretation.py`, `src/eval.py`.

Order inside this spec: 4, then 3, then 9. Findings 3 and 9 consume what 4
builds. The claim-recall spec (finding 6) depends on this one.

## 1. What was verified

### Finding 4: the cause is wider than the log says

`quote_grounded(quote, transcript)` normalizes the whole transcript, labels
and timestamps included. Between any two lines the normalized text contains
`michal šimečka 11 46 cez seba`. So a quote that spans two lines fails even
when the lines are adjacent lines of one speaker with nothing in between.
`d9OlQlzRbf4` lines 56 and 57 (`11:42`, `11:46`) are that case. No other
speaker's line sits between them.

The extractor's stored quote for the growth claim was
`"Slovensko malo v ročný rast v V minulom 0,3"`. It is Šimečka's lines
543, 545, 546 and 548 joined, without the Blanár crosstalk lines in between,
and without an ellipsis. That is what the speaker said. It cannot match
today.

Not every removal is a split. In `628197`, "568 starostov a vy 30" sits
inside one clean line (line 548). The claim was removed anyway, so the stored
quote was a reworded sentence and not a split. Joining lines does not fix
that case. A fix also needs a way to replace a reworded quote with the
transcript's own words.

Two more points the log does not make:

- `validate_facts` runs after checking. In `628197` 15 of 30 selected claims
  were checked, paid for and then deleted.
- The extraction prompt says "If you cannot find an exact supporting excerpt,
  do not include the claim." In a transcript broken up by overlap separation,
  that line tells the extractor not to emit claims that span lines. This
  feeds finding 6 (see the claim-recall spec).

Removal counts on the stored reports: `628197` 15, `d9OlQlzRbf4` 2,
`629515` 5, `La4bbrF2xPE` 5, `ahTOY653XYc` 3, `617000` 3, `FwAsKj4EtME` 1,
`2Tff9TsvblA` 1, `625729` 1, `kY3l9NRgLg4` 0.

### Finding 3: confirmed

`enforce_accusation_support` keeps only lines where `not ln.crosstalk`
(`validation.py:449`). On `d9OlQlzRbf4` the postal-vote quote is an
ellipsis join of line 755 (clean) and line 756 (`(cez seba) 48-tisíc. No
tak a čo teraz mi vysvetlíte? Počkajte, počkajte.`). Both lines are
Blanár's, and Blanár's clean line 758 follows. The verdict was downgraded
"nepotvrdené priradenie rečníka".

One extra detail: the `(cez seba)` marker covers the whole separated
segment. Line 756 is marked as a whole even though only its first words
overlap Šimečka.

True verdicts skip attribution entirely: `if not accusation: continue` runs
before every check. So a True that rests on crosstalk lines, on another
speaker's line, or on a risky edit keeps its credit. That asymmetry is real.

### Finding 9: confirmed, with a second cause

`_edit_is_risky` returns True for any `split_turn` before it checks the
quote (`validation.py:409`). In `617000` at `01:02:42` the edits on the
matched line are 273 (`split_turn`, "O koľko?" to Marek Gudiak), plus 274,
275 and 276 (spelling fixes outside the quote). The quote "Zvýšenie platov
pre policajtov máme v programovom vyhlásení vlády." is untouched.

The second cause is in `apply_corrections` (`correction.py:240-255`). Each
segment produced by a split gets every edit id of the raw line, the split ids
included. A long raw line hands all of its edits to every segment, so a fact
on segment 2 "depends" on a spelling fix in segment 4.

`617000` has nine notes with "verdikt závisí od opravy prepisu".

## 2. Goals and non-goals

Goals:

1. A claim whose words were spoken by the same speaker across consecutive
   lines grounds the same way as a claim on one line.
2. A reworded quote is replaced by the transcript's own words before
   checking. If no such words exist, the claim is dropped before checking,
   not after.
3. Every claim and fact carries the line numbers its quote came from. Later
   stages read those numbers and do not search again.
4. Crosstalk lines can carry a verdict when the speaker holds the floor around
   them. Only a quote made entirely of isolated interjections is low-trust.
5. An edit clears a verdict only when reverting it would change who said the
   quote or what the quote asserts.
6. Every rule applies to True exactly as it applies to False and Misleading.
7. Every removal and downgrade note names its reason. A quote that matches
   nothing is reported differently from one that matched only after joining.

Non-goals:

- No change to scoring formulas or weights.
- `validate_evidence_list` (behavioral evidence) keeps today's grounding. It
  may switch to the new helper later, after the fact path is proven.

## 3. Design

### 3.1 Speaker runs (`src/transcript_lines.py`)

This module is a leaf and must not import from `src`.

A **run** is a maximal stretch of lines in which one speaker holds the floor.
The run of speaker S starts at a line of S. It continues through:

- further lines of S, clean or crosstalk;
- crosstalk lines of other speakers.

It ends at the first clean line of another speaker.

```python
@dataclass
class Run:
    speaker: str
    line_nos: list[int]        # S's own lines in this run, in order
    clean: bool                # at least one of them is a clean line

def speaker_runs(lines: list[Line]) -> list[Run]
```

A crosstalk line of S that falls inside another speaker's floor (no clean
line of S in that run) forms a run of its own with `clean=False`. That is an
**isolated interjection**.

The question-audit and interruption specs reuse `speaker_runs`.

### 3.2 Grounding (`src/grounding.py`, new)

```python
class GroundingKind(str, Enum):
    LINE = "line"            # one line
    JOINED = "joined"        # consecutive lines of one run
    PARTS = "parts"          # ellipsis parts, each found on its own
    REQUOTED = "requoted"    # quote replaced by transcript words (3.3)

@dataclass
class Grounding:
    kind: GroundingKind
    line_nos: list[int]      # transcript lines the quote's words came from
    text: str                # the transcript's own words for the quote
    ratio: float             # 1.0 for an exact match

def ground_quote(quote: str, lines: list[Line], speaker: str) -> Grounding | None
```

Algorithm:

1. Split the quote on an ellipsis (`...`, `…`). Drop parts shorter than
   `MIN_QUOTE_LEN` normalized characters.
2. For each part, search only the runs of `speaker`. Each run is searched as
   one text: S's lines with markers stripped and labels removed, joined by a
   space, with a map from token offset back to line number.
3. First try an exact normalized substring. If that fails, use `best_window`
   on the run's tokens and accept a ratio of at least `GROUND_MIN_RATIO`
   (0.80). Today's fuzzy rule (longest common block at 60%) is too loose to
   justify replacing a quote with transcript words.
4. Parts must be found in transcript order. All parts must lie within
   `MAX_PARTS_SPAN_S` (120 s) from the first matched line to the last. This
   bound keeps a quote from being assembled out of a whole debate. It is a
   declared ceiling, reported in the note when it causes a rejection.
5. `text` is the matched transcript words, parts joined by ` … `.
   `line_nos` is the union of lines the matched tokens came from.

The result is `LINE` when one line holds the match, `JOINED` when one part
spans several lines of a run, and `PARTS` when there are two or more parts.

Grounding never looks at another speaker's lines. When the quote is found
only under another speaker, the result is None. The note in 3.4 says so.

### 3.3 Grounding claims before selection (`src/agents.py`, `src/grounding.py`)

The new step `ground_claims(claims, lines, *, requote_llm)` runs right after
extraction, before `select_claims`:

1. `ground_quote` for each claim. On success, set:
   - `claim.quote = grounding.text`, so checkers and later stages see the
     transcript's words;
   - `claim.quote_lines = grounding.line_nos`;
   - `claim.grounding = grounding.kind`.
2. Claims that fail go to one batched **requote** call
   (`generate_json`, `judge_model`). For each failed claim the prompt
   gives the claim text, the failed quote, and candidate windows: the
   speaker's runs whose lines share the claim's number tokens, or failing
   that, the runs with the highest `best_window` score for the quote. Up to 3
   windows of at most 12 lines each. The model returns, for each claim id,
   either an excerpt copied from one window or `none`.
3. A returned excerpt goes through `ground_quote` again. On success the kind
   is `REQUOTED` and the original quote is kept in `claim.quote_extracted`.
   On failure, or on `none`, the claim is dropped here, before selection and
   before any checking.

If the requote call fails (exception), every ungrounded claim is dropped and
a note says the call failed. The run continues.

### 3.4 Notes

Each outcome has a separate note:

- `Grounded claim #N across K lines (joined)`. Info only, one summary line
  per run listing counts per kind.
- `Requoted claim #N: "<old>" -> "<new>"`.
- `Removed claim #N before checking: quote matches nothing said by <speaker>`.
- `Removed claim #N before checking: quote matches only <other speaker>'s words`.
- `Removed claim #N before checking: quote parts are more than 120 s apart`.

The old note text "Removed ungrounded/hallucinated claim" stays only in
`validate_facts`, as the final safety net.

### 3.5 Carrying line numbers to facts

`ExtractedClaim` and `VerifiedFact` gain these fields, set only by code
(cleared when the LLM writes them, as `clear_interpretation` does today):

- `quote_lines: list[int] = []`
- `grounding: str = ""`
- `quote_extracted: str = ""`

`reconcile_checks` copies them from claim to fact, next to `quote`.
`locate_window` in `src/interpretation.py` uses `quote_lines[0]` as the
anchor when it is present and keeps its probe search as the fallback.

### 3.6 `validate_facts` (`src/validation.py`)

`validate_facts(facts, transcript)` becomes
`validate_facts(facts, lines)`. For each fact:

- When `quote_lines` is set, re-check that the quote still grounds on those
  lines (cheap, exact). This catches a checker that rewrote `quote`.
- Otherwise (old data, tests), call `ground_quote`.

`validate_report` gets `lines` from its caller. The behavioral evidence
lists keep using the transcript string (non-goal).

### 3.7 Accusation and attribution guard (findings 3 and 9)

`enforce_accusation_support` becomes `enforce_attribution` and runs on every
verdict except Unverified and Contested. It keeps its code-owned fields
(`quote_raw`, `timestamp`, `transcript_edits`), which it resets first, as
today.

For each fact:

1. **Too short.** Same as today: a quote under `MIN_QUOTE_LEN` cannot be
   attributed. Downgrade to Unverified for every verdict, with the reason
   "citácia je príliš krátka na overenie".
2. **Lines.** Use `fact.quote_lines` when present. Otherwise use
   `ground_quote(fact.quote, lines, fact.speaker)`. If there is no grounding,
   downgrade with "nepotvrdené priradenie rečníka".
3. **Isolated crosstalk (finding 3).** If every line in `quote_lines` belongs
   to a run with `clean=False`, the quote rests only on interjections spoken
   over someone else. Downgrade with "citácia len z prekrývajúcej sa reči".
   Otherwise, crosstalk lines inside a run where the speaker holds the floor
   count like clean lines.
4. **Raw support.** Same as today: `raw_quote_support` against the raw lines
   behind `quote_lines`, the 0.85 similarity floor, and the number-run and
   negation checks. These apply to every verdict.
5. **Edits (finding 9).** Only edits that pass 3.8 count. Any such edit
   downgrades with "verdikt závisí od opravy prepisu".

`timestamp` is the timestamp of the first line in `quote_lines`.
`transcript_edits` lists only the edits that touch the quote's matched span
(3.8), not every edit on the line.

The fidelity gate (`src/fidelity.py`) stays accusation-only. It judges
whether evidence refutes the reading, and has no meaning for True.

### 3.8 When an edit decides the verdict (`src/correction.py`, `src/validation.py`)

The test is: if this one edit were refused, would the quote still be this
speaker's words, with the same proposition?

**Provenance.** `apply_corrections` gives each output `Line` two more
fields:

- `raw_speaker: str`, the label of the raw line it came from;
- `span: tuple[int, int]`, its character range inside the corrected raw
  line.

It stops copying edit ids that sit in other segments. A segment keeps:

- the ids of non-split edits whose `after` text falls inside the segment;
- the ids of the splits whose cut points are its boundaries.

**Split edits.** A split is decisive for a quote only when the segment the
quote matched has `speaker != raw_speaker`. In that case the split is what
gave these words to this speaker. When the segment kept the raw line's
speaker, refusing the split leaves the words with the same speaker, so the
split is not decisive. The existing test
`test_quote_from_the_first_half_of_a_split_line_is_downgraded` asserts the
opposite. It flips to "keeps the verdict", and the reason goes in the test's
comment.

Moderator and insert lines (`tail_owners`) hand the tail to the guest, so
those segments have `speaker != raw_speaker` and stay decisive.
`test_split_turn_dependent_quote_is_downgraded` keeps passing.

**Other edits.** Only edits whose corrected text overlaps the quote's
matched character span count. For those, compare the casefolded word
multisets of `before` and `after`:

- equal (a case-only change): decisive only when a word in `risky_words`
  changes first-letter case (`hlas` to `Hlas`). Both `KDh` to `KDH` and
  `financial times` to `Financial Times` are not decisive.
- different: decisive only when the symmetric difference contains a word in
  `risky_words` (a name appears or disappears). `ľudi` to `ľudí` and
  `Slovenku` to `Slovensku` are not decisive. `Fico` to `Fica` stays
  decisive, which keeps `test_spelling_edit_changing_a_capitalised_word_is_risky`.
- `proper_noun` edits whose casefolded words differ: always decisive, as
  today.

Number changes and negation flips are already refused by `check_edit`, and
step 4 of 3.7 catches them against raw anyway.

## 4. Data model changes

| Model | Field | Default | Owner |
| --- | --- | --- | --- |
| `Line` | `raw_speaker: str \| None` | `None` (means same as `speaker`) | `apply_corrections` |
| `Line` | `span: tuple[int, int] \| None` | `None` | `apply_corrections` |
| `ExtractedClaim`, `VerifiedFact` | `quote_lines: list[int]` | `[]` | code |
| `ExtractedClaim`, `VerifiedFact` | `grounding: str` | `""` | code |
| `ExtractedClaim`, `VerifiedFact` | `quote_extracted: str` | `""` | code |

Old reports load unchanged, because every field has a default.

## 5. Rollout

These are deterministic fixes. They replace the old behavior directly, with
no flag. The requote call is the only new LLM call. It runs only for claims
that failed grounding (0 to 15 per episode on the stored set).

## 6. Tests (offline)

`tests/test_grounding.py` (new):

- `speaker_runs`: other speakers' crosstalk lines do not break a run; another
  speaker's clean line does; an isolated interjection gets `clean=False`.
- Adjacent lines of one speaker: the `d9OlQlzRbf4` 11:42/11:46 fixture
  grounds as `JOINED`.
- Run with interleaved crosstalk: the 45:13-45:18 fixture and the quote
  "Slovensko malo v ročný rast v V minulom 0,3" ground as `JOINED`.
- An ellipsis quote within 120 s grounds as `PARTS`. The same parts 10 min
  apart are rejected with the span reason.
- Another speaker's words: None.
- Reworded quote plus a fake requote LLM returning a verbatim excerpt:
  `REQUOTED`, with `quote_extracted` kept. Fake LLM returning `none`: dropped
  before selection, with the "matches nothing" note.

`tests/test_accusation_guard.py`:

- Postal-vote fixture (clean 755, in-run crosstalk 756, clean 758): the
  Misleading verdict stays.
- A quote only on an isolated interjection: False becomes Unverified **and**
  True becomes Unverified.
- `617000` 01:02:42 fixture with the "O koľko?" split plus three spelling
  edits outside the quote: the verdict stays.
- `KDh` to `KDH` inside the quote: stays. `financial times` to
  `Financial Times`: stays. `hlas` to `Hlas` with `hlas` in risky_words:
  downgraded.
- A True verdict on another speaker's line: downgraded.
- The split test that flips, with an updated comment.

`tests/test_correction.py`: `raw_speaker` and `span` are set, and segment
edit ids no longer leak across segments.

The suite stays green (485 passed at baseline).

## 7. Offline replay and acceptance

New `src/eval.py` command `guard-replay --only <ep>`. It needs no LLM:

1. Loads the stored report, `data/transcripts/<ep>.corrected.txt`, the raw
   transcript with the speaker map applied, and `<ep>.corrections.json`.
2. Recovers each fact's original verdict from its "Downgraded X->Unverified"
   note (matched on the claim prefix) and runs `enforce_attribution` again.
3. Prints the verdicts that changed, with reasons.

Acceptance:

- `617000`: at most 2 of the 9 "závisí od opravy prepisu" downgrades remain,
  and each one that remains names an edit inside the quote.
- `d9OlQlzRbf4`: the postal-vote claim keeps Misleading.
- `La4bbrF2xPE` 58:42 (Financial Times): keeps its verdict.
- Across the ten stored episodes, the replay lists every True that becomes
  Unverified. A person reviews that list before merge.

Live rerun (`d9OlQlzRbf4`, `617000`, `628197`):

- `d9OlQlzRbf4`: the Šimečka 11:42 claim and the 0,3 growth claim reach the
  checkers and appear in the facts.
- `628197`: claims removed before checking are at most 3, and each removal
  note says why.
- No fact in any report has an empty `quote_lines`.
