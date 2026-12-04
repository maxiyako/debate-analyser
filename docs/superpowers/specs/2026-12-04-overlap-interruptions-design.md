# Interruptions from overlap lines (finding 5)

Source: `docs/improvements.md` finding 5. Written fresh.

Modules: `src/scoring.py` (`transcript_speaker_stats`,
`apply_deterministic_moderator_metrics`, `SpeakerScore`), and
`src/transcript_lines.py` (`speaker_runs` from the quote-grounding spec). No
LLM.

## 1. What was verified

`transcript_speaker_stats` computes the interruption proxy only when at
least 50% of lines end with terminal punctuation (`scoring.py:217`). On every
overlap-separated debate the share is 28-44%, so the proxy is never
published. Confirmed.

The overlap lines already carry the signal. A prototype on the stored
corrected transcripts counted overlap regions (consecutive `(cez seba)`
lines). In each region, the floor holder is the speaker of the last clean
line before it, and an entrant is any other speaker in the region:

| Episode | Regions | Entries by speaker | Entrant had the next clean line |
| --- | --- | --- | --- |
| `d9OlQlzRbf4` | 275 | Král 100, Blanár 86, Šimečka 65 | 44, 31, 30 |
| `628197` | 248 | Gudiak 111, Eštok 57, Šimečka 58 | 40, 29, 25 |
| `FwAsKj4EtME` | 58 | Baránek 33, Eštok 12, Gröhling 10 | 14, 8, 4 |
| `617000` | 0 | (no overlap separation) | |

Two gaps the log does not mention:

- Many regions are backchannel ("áno", "hm", "počkajte"). Counting them as
  interruptions would inflate the count for whoever nods along out loud.
- The punctuation proxy stays the only signal for transcripts without overlap
  separation (`617000`, older episodes). That path must not change.

## 2. Goals and non-goals

Goals:

1. Debates with overlap lines publish an interruption count built from those
   lines.
2. Backchannel does not count.
3. Two numbers are reported separately: entering someone else's speech, and
   taking the floor from them.
4. The moderator audit shows who the moderator cut into, per guest.
5. Transcripts without overlap markers behave exactly as today.

Non-goals: no new discipline, and no weight change. `interruptions_caused`
is not in the score today and stays out of it.

## 3. Design

### 3.1 Overlap regions (`src/scoring.py`)

```python
@dataclass
class OverlapEntry:
    entrant: str
    holder: str
    words: int          # entrant's words inside the region
    took_floor: bool    # entrant has the next clean line after the region
    ts: str

def overlap_entries(lines: list[Line]) -> list[OverlapEntry]
```

A **region** is a maximal stretch of consecutive crosstalk lines. Its
**holder** is the speaker of the nearest clean line before it. A region at the
very start of the transcript (with no clean line before it) is skipped. Each
speaker in the region other than the holder is an **entrant**. Entrants with
fewer than `INTERRUPT_MIN_WORDS` (3) words in the region are skipped as
backchannel. The holder's own crosstalk lines never count.

`took_floor` is True when the first clean line after the region belongs to
the entrant.

Only lines at or after `debate_start` are used, as today.

### 3.2 Which signal is used

`transcript_speaker_stats` chooses per transcript:

- When at least one line has a crosstalk marker, use **overlap mode**:
  - `interruptions_caused` is the number of the speaker's `OverlapEntry`
    items;
  - `floor_takeovers` is the number of those with `took_floor`.
- Otherwise, use **punctuation mode**: today's proxy and its 50% gate,
  unchanged, with `floor_takeovers` left at 0.

`SpeakerStats` and `SpeakerScore` gain `floor_takeovers: int = 0`.
`apply_deterministic_moderator_metrics` returns which mode it used in its
note.

### 3.3 Moderator audit text

Overlap mode adds these findings:

- `Vstupy do cudzej reči (z prekrývajúcej sa reči, bez krátkych prikývnutí):
  <speaker>: <n> (prevzal slovo <m>), ...`, ordered by n.
- `Moderátor vstúpil do reči hostí: <guest>: <n>, ...`, from the moderator's
  entries grouped by `holder`. The sentence is written only when the
  moderator has at least one entry.

Punctuation mode keeps today's sentence. In both modes, nothing is written
when the counts are zero.

## 4. Tests (offline)

`tests/test_scoring.py`:

- A fixture with a guest holding the floor and a moderator crosstalk line of
  5 words, followed by the moderator's clean line: entry counted, with
  `took_floor` True.
- A 1-word "áno" crosstalk line: not counted.
- The holder's own crosstalk lines: not counted.
- A transcript with no markers: today's punctuation results, byte for byte
  (reuse the existing tests).
- A crosstalk region at the start of the transcript: skipped.
- The moderator-by-guest sentence appears only when the moderator has
  entries.

## 5. Acceptance (offline, stored transcripts)

A small `src/eval.py` command, `interruptions --only <ep>`, prints the
entries per speaker and per holder.

- `d9OlQlzRbf4`, `628197`, `FwAsKj4EtME`: counts are published, and each
  speaker's count is at most the prototype figure in §1 (backchannel
  removed).
- `617000`, `kY3l9NRgLg4`: output identical to today's.
- A person reads 20 random counted entries from `d9OlQlzRbf4` and confirms
  that each one is a real cut-in and not backchannel. If more than 3 of the
  20 are backchannel, raise `INTERRUPT_MIN_WORDS` and repeat.
