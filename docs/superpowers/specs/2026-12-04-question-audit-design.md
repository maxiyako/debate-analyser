# Question audit: detection and short answers (findings 1, 8)

Source: `docs/improvements.md` findings 1 and 8. Written fresh; it does not
build on `docs/tier1-improvements-spec.md`.

Modules: `src/questions.py`, `src/report_models.py`, `config.py`,
`src/agents.py` (wiring), `src/eval.py`. It uses `speaker_runs` and
`ground_quote` from the quote-grounding spec.

Findings 1 and 8 share one module and one data flow: detection decides the
answer window, and the window decides the outcome. That is why they are in
one spec.

## 1. What was verified

### Finding 1: confirmed, and the 00:07 item is worse than logged

`d9OlQlzRbf4` stored counts: Šimečka has 21 challenging questions (11
answered, 6 dodged, 2 partial, 2 interrupted), and Blanár has 10.

- The speaker map put `debate_start` at `00:07`. That is the cold open, and
  the live start is `03:10`, so the start filter removed nothing.
- `00:07` and `03:10` are both Král lines with no guest line between, so
  they form one moderator turn. The question kept is "kto z nich už dozrel?"
  (`00:07`). Šimečka's 544-word reply to the real opener at `03:25` ("pán
  Šimečka, začnem dnes netradične u vás ... povedzte dôvody", no `?`) became
  the answer to that monologue question. The pair was labelled `challenging`
  and **dodged**. So the bug adds a false dodge, not only an extra question.
- A turn today means consecutive moderator lines. Overlap separation puts
  guest crosstalk lines inside the moderator's speech. At `27:35` the
  question "Pán Blanár, prečo sme potom iba na / oni napríklad pozorovatelia
  / Pri koalícii ochotných, kde je takmer 40" is three Král lines with
  Blanár crosstalk between them. The turn breaks on each guest line, and no
  piece has `?`.
- `01:02:41` "Stihne sa to? Bude sa to dať? Ako to máte premyslené?" is one
  line. Only the last span is kept, and it was labelled `open`.

Side observation, not in scope: `625729` gives Miroslav Řádek 22 `open`
questions in a multi-guest show. That pattern points to the addressee
fallback ("the next guest who speaks") or to the speaker map. Check it during
the rerun and file it separately if it holds up.

### Finding 8: confirmed

`questions.py:202` forces `interrupted` when `answer_words < 15`, without
reading the model's outcome. The stored cases:

- `625729` 32:12: the moderator himself asks for "veľmi stručná odpoveď".
  The answer is "jednoznačne áno, ja to hovorím stále." (6 words), stored
  `interrupted`.
- `kY3l9NRgLg4` 05:07 (11 words), `617000` 01:06:25 twice (11 and 12
  words), `d9OlQlzRbf4` 01:07:14 "áno" (1 word) and 01:07:16 (12 words).

The window ends at the next moderator line that has a `?` of 4 or more
words. At `d9OlQlzRbf4` 01:07:14-01:07:19 the moderator speaks four lines in
five seconds, so each window holds one or two guest words.

## 2. Goals and non-goals

Goals:

1. A moderator ask counts from what was asked, not from whether the ASR wrote
   a `?` on one line.
2. A moderator turn survives crosstalk from guests.
3. A monologue before any guest has spoken is never a question to a guest.
4. A repeat of the same demand to the same guest is one question. Its answer
   window covers every repeat, so pressing on a dodge is judged as one
   question with the full reply.
5. `kind` is decided from the ask and its context, never from the answer.
6. A finished short answer counts as answered, and a short evasion as a
   dodge. `interrupted` needs evidence that the guest was cut off.
7. Every count is reproducible from stored inputs. Code owns the span, the
   timestamp, the addressee check, the merging of repeats, the answer windows
   and the counts.

Non-goals:

- No change to the responsiveness formula, the partial weight or the prior in
  `src/scoring.py`.
- No Slovak word lists for deciding what is a question. The existing vocative
  matcher stays only as one of the ways to find the addressee.

## 3. Design

### 3.1 Moderator turns (`src/questions.py`)

```python
@dataclass
class Turn:
    id: int
    line_nos: list[int]      # moderator lines, in order
    ts: str                  # first moderator line
    text: str                # moderator text, markers stripped
```

A turn starts at a moderator line. It runs through further moderator lines,
clean or crosstalk, and through other speakers' crosstalk lines. It ends at
the first clean line of another speaker. This is `speaker_runs` restricted
to the moderator.

### 3.2 Ask extraction (LLM, new phase)

Flag: `question_extract_enabled` (default False until the acceptance in §6
passes; then True).

Turns are sent in batches of `question_extract_batch` (default 25). Each turn
is rendered as:

```
TURN 41 [27:35]
  context before: <up to 2 lines, speaker-labelled>
  MODERATOR: <turn text, line timestamps kept>
  context after:  <up to 2 lines, speaker-labelled>
```

Each batch also gets the guest list, and the last 15 counted asks from
earlier batches (`key`, addressee, `demand`) so that repeats across a batch
boundary can be linked.

The prompt asks for every distinct demand the moderator puts to a guest,
including demands with no `?` ("povedzte dôvody", "legitímne sa vás
pýtam ..."). For each ask:

```python
class ExtractedAsk(BaseModel):
    turn_id: int
    span: str              # moderator words copied from the turn; fragments joined with " … "
    addressee: str         # a guest name from the list, "all", or "none"
    kind: str              # challenging | open | procedural | rhetorical
    demand: str            # one Slovak sentence: what answer is demanded
    repeat_of: str | None  # key of an earlier ask with the same demand to the same guest
```

Prompt rules, in plain words:

- Several questions in one turn about one demand ("Stihne sa to? Bude sa to
  dať? Ako to máte premyslené?") are one ask whose span covers all of them.
- A question the moderator answers himself in the same turn, or a setup line
  ("je v Poľsku cvičenie?" followed by his own statement), is `rhetorical`.
- Opening and closing words to the audience are not asks.
- Judge `kind` by what the ask demands. The context after is there to see
  who speaks next. It is not there to judge the answer.

Code then decides each ask:

1. **Grounding.** `span` must ground in the turn's moderator text
   (`ground_quote` restricted to the turn lines). Failing that, the ask is
   dropped with a note. The question text stored is the grounded transcript
   text. The timestamp is that of the first grounded line.
2. **Before the debate.** An ask that comes before the first guest line in
   the transcript is dropped with the note "before any guest spoke". This
   does not depend on `debate_start`, which was wrong in `d9OlQlzRbf4`.
3. **Addressee.**
   - A guest name: accepted as given.
   - `all` or `none`: resolve with the vocative matcher on the turn. Failing
     that, take the next guest with a clean line within the window. Failing
     that, drop the ask.
   - A name not on the list: treated as `none`.
4. **Repeats.** `repeat_of` is accepted only when it names an earlier counted
   ask with the same addressee. A repeat is not a new item. It is appended to
   the original's `repeats` list (timestamp and span), and it extends the
   original's answer window (3.3). A `repeat_of` that fails the check is
   ignored, and the ask counts as new.
5. **Keys.** Each counted ask gets `key = f"{turn_id}.{n}"`. The ids
   (`QuestionItem.id`) stay sequential over counted items.

When the extraction call fails for a batch, that batch falls back to today's
`?` detector for its turns, and a note names the batch. When the whole phase
fails, the whole audit falls back.

### 3.3 Answer windows (code)

An item's window is the addressee's lines, clean and crosstalk, markers
stripped. It runs from the end of the item's turn to the start of the next
turn that holds a **new** counted ask (not a repeat, not `procedural`). When
the item has repeats, the window runs to the next new ask after its last
repeat. Lines that fall inside a repeat's own turn are not answer lines.

`answer_words` is the size of that window. `answer_text` (not serialized) is
passed to the classifier, cut at 2,000 characters from the start. Today's cut
is 1,500.

The item also records `cut_evidence: bool`, computed in code. It is True
when the addressee's last line in the window:

- is a crosstalk line, or the next line by another speaker is a crosstalk
  line within 3 s of it; or
- (only in transcripts with no crosstalk markers at all) does not end with
  terminal punctuation.

### 3.4 Outcome classification (finding 8)

The classifier no longer sets `kind`. It sets only `outcome`, for items whose
`kind` is `challenging`. Each block it sees:

```
#12 [01:07:14] to Michal Šimečka
DEMAND: <demand>
QUESTION: <grounded span>  (+ repeats, with timestamps)
ANSWER (3 words): áno ... Áno, alebo si požičajú.
ENDED BY: Braňo Král [01:07:19]: Že či im niekto, ak majú na
```

Prompt changes:

- The `kind` taxonomy is removed from this prompt.
- "A short answer can be complete: 'áno', 'nie', or one sentence that gives
  the position, number or responsibility demanded is `answered`. Length is
  not evidence of evasion."
- "`interrupted` only when the guest was cut off before reaching the core of
  an answer."

Code rules, replacing the 15-word force:

| Condition | Outcome |
| --- | --- |
| `answer_words == 0` | `interrupted` (no chance to answer) |
| LLM `interrupted` and `cut_evidence` | `interrupted` |
| LLM `interrupted` and no `cut_evidence` | `answered`, with a note (doubt resolves to answered, as today) |
| LLM `partial` / `dodged` with a grounded quote | as given |
| LLM `partial` / `dodged` without a grounded quote | `answered`, with a note (as today) |

The evidence quote's minimum length is
`min(_MIN_EVIDENCE_CHARS, len(normalize(answer_text)))`. A whole three-word
evasion can then serve as its own evidence. `MIN_ANSWER_WORDS` is deleted.

### 3.5 Unchanged consumers

`question_counts`, `question_balance_finding` and the responsiveness
discipline read `kind` and `outcome` exactly as now. The balance sentence and
the denominator change only because the list changes.

## 4. Data model changes (`src/report_models.py`)

`QuestionItem` gains:

- `demand: str = ""`
- `repeats: list[str] = []`, with entries of the form `"[ts] span"`
- `cut_evidence: bool = False`
- `source: str = "extract"`, or `"legacy"` when the `?` detector produced the
  item

Old reports load unchanged.

`config.py` gains `question_extract_enabled: bool = False` and
`question_extract_batch: int = 25`. The extraction uses `judge_model` (or
`gemini_model`), with temperature 0.

## 5. Tests (offline, fake LLM)

`tests/test_questions.py`:

- Turn building: guest crosstalk lines inside moderator speech do not split
  the turn (`27:35` fixture). A guest's clean line does.
- An ask before the first guest line is dropped (`00:07` fixture), and the
  `03:25` ask with no `?` is counted and gets Šimečka's reply.
- An ask span that does not ground is dropped with a note.
- A valid repeat merges and extends the window. A repeat to a different
  addressee becomes a new item.
- Failure of one batch: only that batch uses the legacy detector.
- Short answers: "áno" plus LLM `answered` gives `answered`; a 6-word answer
  plus LLM `answered` gives `answered`; LLM `interrupted` without cut
  evidence gives `answered` with a note; with cut evidence it gives
  `interrupted`; 0 words gives `interrupted`.
- The whole short evasion "To je technikália." is accepted as dodge evidence.
- The classifier prompt contains no `kind` taxonomy.

## 6. Replay and acceptance

New `src/eval.py` command `questions-replay --only <ep> [--runs N]`. It runs
the audit (extraction plus classification, live LLM) on a stored corrected
transcript and the stored speaker map. It prints per-guest counts, the items
that differ from the stored report, and, for `--runs 3`, the per-guest spread
of `challenging`.

Hand-checked expectations (from the full read in finding 1):

- `d9OlQlzRbf4`: `challenging` for Blanár at least 13 and for Šimečka at most
  15. No balance sentence (the stored one says 21 : 10). The `00:07` item is
  absent. The `03:25` opener is present for Šimečka. `27:35`, `39:08` and
  `01:02:41` are present for Blanár.
- `625729` 32:12, `kY3l9NRgLg4` 05:07, `617000` 01:06:25 (both),
  `d9OlQlzRbf4` 01:07:14: none is `interrupted`.
- `--runs 3` on `d9OlQlzRbf4`: per-guest `challenging` spread at most 2.

Then a live full rerun of `d9OlQlzRbf4`, `617000` and `628197` with the flag
on. Compare the responsiveness lines with the stored ones, and note every
move of more than 10 points with its cause.
