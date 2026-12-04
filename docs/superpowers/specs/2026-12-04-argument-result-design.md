# Argument result: who carried the exchanges (finding 10)

Source: `docs/improvements.md` finding 10. Written fresh.

Decision (owner, 2026-12-04): this is a **separate result next to the
fair-play index**. It is not a fifth discipline. `_DISCIPLINE_WEIGHTS` and
the final score stay unchanged.

Modules: new `src/argument.py`, `src/scoring.py` (`DebateVerdict` field and
method note), `src/agents.py` (wiring), `main.py` (console line),
`config.py`, `src/eval.py`.

This spec depends on the question-audit spec (exchanges start at counted
asks) and on the quote-grounding spec (quotes are grounded with
`ground_quote`). Both have fallbacks, so it can ship first if needed.

## 1. What was verified

`score_report` builds the final score from truthfulness, manipulation,
responsiveness and civility. The method note already says it is "not a
measure of who persuaded the audience". No stage looks at the exchange
between guests. The `kY3l9NRgLg4` example holds in the transcript: Ráž's debt
figures at 08:27 and Vallo's turn to the national debt at 10:14. Nothing in
the report can say that this exchange went to Ráž.

The improvements log asks for a "fifth discipline" and in the same paragraph
says "the fair-play index stays what it is". These two cannot both hold.
The owner's decision above settles it.

## 2. Goals and non-goals

Goals:

1. Each exchange gets a result: which guest's points stood, which were met,
   which were conceded, and which were left unanswered.
2. The debate gets an argument winner, or "nerozhodne", from those results.
3. The result rests on engagement with the other side's point. It does not
   rest on tone, politeness, volume, word count or fewer checked errors.
4. A point that rests on a foul does not stand, where a foul is a
   False/Misleading checked claim or an incivility item. Fouls stay counted
   where they are now.
5. Party and name priors are kept out of the judgment as far as code can do
   it.
6. Every point is grounded in the transcript, and the code-owned aggregation
   can be replayed.

Non-goals:

- No change to the fair-play score or its winner rule.
- The judge does not fact-check. Truthfulness stays the truthfulness
  discipline's job.
- No audience-persuasion model.

## 3. Design

### 3.1 Exchanges (code)

An exchange is the transcript block between two consecutive counted asks
from the question audit (a new ask, not a repeat). The block before the first
ask, the intro, is not judged. Blocks with fewer than 120 guest words merge
into the previous block. The last block runs to the end, minus the closing
moderator turn.

Fallback when the audit is empty or failed: fixed blocks of about 5 minutes,
cut at the nearest moderator turn.

Each exchange records `start_ts`, `end_ts`, `line_nos` and the topic (the
counted ask's `demand`, or empty in fallback mode).

### 3.2 Anonymization (code)

Before judging, guest names in the block are replaced by stable labels
(`Rečník A`, `Rečník B`, ...). This covers speaker labels and, inside the
text, every word of each guest's name (from the speaker map and the briefing
participants), inflected forms included: a word that shares at least the
first 5 characters with a name word is replaced. Party names stay, because
they are content. The label order is a seeded shuffle based on the episode
id, so that the coalition guest is not always A. The moderator stays
`Moderátor`. The mapping is kept so results can be mapped back.

### 3.3 Judging (LLM)

Flag: `argument_enabled` (default False until §6 passes).

Batched calls (`generate_json`, `judge_model`, temperature 0), 4 exchanges
per call:

```python
class ArgPoint(BaseModel):
    by: str                 # "Rečník A"
    against: str            # the speaker the point answers or attacks, or "" (an opening point)
    point: str              # one Slovak sentence
    quote: str              # by's words copied from the block
    response: str           # met | conceded | deflected | unanswered
    response_quote: str     # the other side's words copied from the block; "" when unanswered
    response_reason: str    # one Slovak sentence: why this response label

class ExchangeJudgement(BaseModel):
    exchange_id: int
    points: list[ArgPoint]
    summary: str            # one Slovak sentence, neutral
```

Prompt rules, in plain words:

- A point is a reason, figure or challenge given for a position, or against
  the other side's position. Insults, labels and slogans are not points.
- `met`: the other side answered this specific point with a reason or a
  figure on the same subject.
- `conceded`: the other side accepted it, wholly or in part.
- `deflected`: the other side replied but moved to another subject (for
  example, from city debt to national debt).
- `unanswered`: the other side never addressed it in this exchange.
- Do not judge whether a claim is true. Do not reward tone, confidence,
  length or interrupting. Judge each label the same way regardless of who is
  A or B.
- `response_reason` names what the reply did with the point, in terms of
  subject and content. Example: "B odpovedal o štátnom dlhu, nie o dlhu
  mesta, ktorý A uviedol." Do not use evaluative words about the speakers.

### 3.4 Validation and voiding (code)

For each point:

1. `quote` must ground in `by`'s lines of the block. `response_quote`, when
   given, must ground in `against`'s lines. A point whose `quote` does not
   ground is dropped. A `met`, `conceded` or `deflected` response whose
   quote does not ground becomes `met`. A point stands only on evidence, so
   doubt goes against the point. `unanswered` needs no quote.
2. **Foul voiding.** The point is void when its quote lines overlap
   `quote_lines` of a fact by the same speaker with verdict False or
   Misleading, or when an incivility evidence quote of that speaker grounds
   on the same lines. Void points are listed with their reason and never
   stand.
3. **Point status.** Code sets `status` and `status_reason` on every point,
   so no point leaves the report without an explanation:

   | status | status_reason (code-written) |
   | --- | --- |
   | `stands` | `"<label>: <response_reason>"` (label is conceded, deflected or unanswered) |
   | `met` | `"met: <response_reason>"` |
   | `downgraded` | `"model: <label>; odpoveď nenájdená v prepise -> met"` |
   | `dropped` | `"citácia bodu nenájdená v prepise"` |
   | `void` | `"opiera sa o <verdict> tvrdenie: <fact claim prefix>"` or `"opiera sa o neslušnosť: <quote prefix>"` |

   The model's original label is always kept in `model_response`, next to
   the final one.

### 3.5 Aggregation (code)

A point **stands** when it is not void and its response is `conceded`,
`deflected` or `unanswered`. A point that was met does not stand. That is
the normal back-and-forth.

Per exchange, each guest's standing points are counted. The exchange goes to
the guest with more standing points, provided the lead is at least 1 and the
leader has at least 1 conceded or unanswered point. Otherwise the exchange is
`nerozhodne`. With three or more guests, an exchange can only go to one
guest. A tie for the lead is `nerozhodne`.

Each exchange gets a code-written `rationale` that lists the standing points
per side by cause, then the rule that decided the exchange:

- `"A: 2 obstáli (1 nezodpovedaný, 1 odbočenie), B: 0 -> výmena pre A"`
- `"A: 1, B: 1 -> nerozhodne (rovnosť)"`
- `"A: 1 obstál (odbočenie), B: 0 -> nerozhodne (chýba nezodpovedaný alebo
  priznaný bod)"`

Names are mapped back from the labels before the rationale is stored.

Debate level:

- `exchanges_won` and `exchanges_decided` per guest.
- The argument winner is named when at least 4 exchanges are decided and the
  leader has won at least 2 more than the runner-up. Otherwise the result is
  "nerozhodne".
- When scoring status is not `ok` (identity in doubt), no argument winner is
  named, as for the identity-sensitive disciplines.
- Shows with more than 4 guests are skipped, and a note says why (see §7).
- A code-written `rationale` states the counts and the rule, then lists the
  decided exchanges by id, timestamp and topic. Example: `"Ráž vyhral 5 z 8
  rozhodnutých výmen, Vallo 2 (rozdiel 3 ≥ 2) -> víťaz argumentácie Ráž.
  Rozhodli: E2 [08:27] dlh mesta, E4 [14:10] ..."`. When there is no winner,
  it names the rule that blocked one (too few decided exchanges, or a lead
  under 2).

From the debate rationale to an exchange, to a point, to a quote: every step
is stored, and a reader can follow it without rerunning anything.

### 3.6 Storyline (LLM prose, built only from the results)

The report also gets a short neutral narrative of how the argument went:
3-6 paragraphs in chronological order, in Slovak.

Input, all after names are mapped back:

- the exchange list (id, timestamp, topic, rationale);
- each exchange's points (point, status, status_reason);
- the debate rationale.

The model never sees the transcript, the verdicts or the fair-play score, so
it can only retell what the trace already holds.

Output:

```python
class StoryParagraph(BaseModel):
    text: str
    exchange_ids: list[int]   # the exchanges this paragraph retells; at least one

class Storyline(BaseModel):
    paragraphs: list[StoryParagraph]
```

Prompt rules: retell, do not judge again. Every paragraph names the exchanges
it rests on. The outcome must match the code result. Use no evaluative
adjectives for the speakers ("presvedčivý", "arogantný"). Treat all speakers
symmetrically.

Code checks, each failure dropping the paragraph with a note:

- `exchange_ids` must be non-empty and must exist;
- the paragraph may contain no number, date or figure absent from its input
  (the `unsupported_numbers` pattern from `src/interpretation.py`);
- it may name no person other than the guests and the moderator;
- the last paragraph must state the same winner as the code result, or
  "nerozhodne". If it does not, the whole storyline is replaced by the
  fallback.

**Fallback** (LLM failure, or no paragraph left after the checks): a
template storyline written by code, one sentence per decided exchange built
from its topic and rationale, plus the debate rationale. The report always
has a storyline when the argument result exists.

Storyline is one extra call (`judge_model`, temperature 0).

### 3.7 Output (`src/scoring.py`, `main.py`)

`DebateVerdict` gains:

```python
class PointResult(BaseModel):
    by: str
    against: str
    point: str
    quote: str
    response_quote: str
    model_response: str        # the model's label
    response: str              # final label after validation
    response_reason: str
    status: str                # stands | met | downgraded | dropped | void
    status_reason: str

class ExchangeResult(BaseModel):
    id: int
    start_ts: str
    end_ts: str
    topic: str
    winner: str                # guest name or "nerozhodne"
    rationale: str             # code-written, see 3.5
    summary: str               # model's neutral one sentence
    points: list[PointResult]

class ArgumentResult(BaseModel):
    winner: str = ""
    rationale: str = ""                           # code-written, see 3.5
    per_speaker: dict[str, dict[str, int]] = {}   # won, decided, standing, conceded, void
    exchanges: list[ExchangeResult] = []
    storyline: Storyline | None = None
    storyline_source: str = ""                    # "llm" or "template"
    notes: list[str] = []

argument: ArgumentResult | None = None
```

A method note says: "Výsledok argumentácie je samostatné hodnotenie výmen
(kto obstál s argumentom), nie je súčasťou fair-play skóre."

`main.py` prints the debate rationale line, then the storyline paragraphs,
each with its exchange ids.

Whether the Facebook post mentions the argument result is an open question
for the owner (§7). Until it is answered, the publisher excludes the field.

## 4. Bias controls and their checks

- Anonymization (3.2) and the seeded label order.
- **Swap check.** In `src/eval.py`, `argument-replay --only <ep> --swap`
  judges the same exchanges with the labels reversed. Agreement means the
  same exchange winner after mapping back. It must be at least 80% per
  episode on the validation set before the flag is turned on. For each
  exchange where the runs disagree, it prints both rationales and the
  differing point statuses side by side.
- A name-leak check in code: after anonymization, no guest name word may
  remain in the block. If one does, the exchange is skipped with a note.

## 5. Tests (offline, fake LLM)

`tests/test_argument.py` (new):

- Exchange building from asks; merging of short blocks; the fallback blocks.
- Anonymization: inflected surnames are replaced; the moderator is kept; the
  name-leak check skips the block.
- An ungrounded point is dropped; an ungrounded deflection or concession
  becomes `met`.
- Voiding by a False fact on overlapping lines and by an incivility quote.
- Aggregation: a met point does not stand; the lead rule; three-guest ties;
  the winner margin; no winner when status is degraded.
- Every point has a `status` and a non-empty `status_reason`. A downgraded
  point keeps `model_response`.
- The exchange rationale text for: a win, a tie, and a lead without a
  conceded or unanswered point.
- The debate rationale lists exactly the decided exchanges, and names the
  blocking rule when there is no winner.
- Storyline checks: a paragraph without exchange ids, with an unknown id,
  with a number not in its input, or naming an outside person is dropped. A
  final paragraph whose winner differs from the code result triggers the
  template fallback. An LLM failure gives the template storyline.
- `score_report` output is unchanged except for the new field (assert the
  scoreboard is identical with and without `argument`).

## 6. Acceptance (live)

On `d9OlQlzRbf4`, `617000` and `kY3l9NRgLg4`:

- Swap agreement is at least 80%.
- `kY3l9NRgLg4`: the exchange holding 08:27-10:14 records Ráž's debt point
  as standing (Vallo deflected).
- A person reviews every decided exchange of one episode and disagrees with
  at most 1 in 5.
- A person reads each storyline and finds no sentence the trace does not
  support.
- Cost: at most 5 extra calls per episode (judging plus the storyline).

## 7. Open questions for the owner

1. Should the Facebook post name the argument winner, and if so, next to or
   below the fair-play winner? Decided 2026-12-04: the storyline and the
   rationale stay in the report only. The publisher excludes `argument`.
2. Should multi-guest shows (`625729`, with 19 speakers) skip the argument
   result? It is meaningful mainly for 2-4 guests. Default in this spec: skip
   when there are more than 4 guests.
