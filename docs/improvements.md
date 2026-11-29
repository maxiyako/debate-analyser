# Improvements

Log of pipeline failures worth fixing. Each entry is one observed failure, the
mechanism in code, and the evidence. New findings go at the bottom as the next
number. This is not a design spec.

From 2026-11-10 the stored reports run claim interpretation
(`src/interpretation.py`) and overlap separation. Recovered overlap stays
marked `(cez seba)`. Findings 3 to 7 were checked only on that set:
`628197`, `629515`, `La4bbrF2xPE`, `ahTOY653XYc`, `FwAsKj4EtME`,
`2Tff9TsvblA`, `d9OlQlzRbf4`. Older reports are not evidence for those
findings.

## 1. A moderator question exists only when a line contains `?`

`src/questions.py` decides that a moderator line contains a question by a
character test, then keeps one question per turn. The published count of
"podstatné otázky" is that list after an LLM labels survivors `challenging`.

### Mechanism

`_questions` keeps a span only when it matches `[^.!?]*\?` and the span has at
least `MIN_QUESTION_WORDS` (4) whitespace-separated words. The `?` may sit
mid-line. Words such as "prečo", "či", or "pýtam sa" do not qualify on their
own.

`extract_question_candidates` walks consecutive moderator lines as one turn.
If any line in the turn passes `_questions`, the candidate is the last such
span on the last such line. Earlier questions in the same turn are dropped.
A question split across two lines is judged per line: the line that holds the
`?` must itself have four words. "Prekáža vám, že v" / "toto rastie?" loses
the question, because "toto rastie?" has two words. "Stihne sa to?" (3 words)
is dropped. "Bude sa to dať?" (4) is kept. "Viete to garantovať?" (3) is
dropped.

The addressee is the last "pán/pani/pane …" in the turn. With no vocative, it
is the next guest who speaks. The answer is that guest's lines until the next
moderator line that itself passes `_questions`.

An LLM then sets `kind` to `challenging`, `open`, `procedural`, or
`rhetorical`. `question_balance_finding` counts only `challenging`. It appends
"Nepomer podstatných otázok moderátora" when the gap is at least 4 and the
higher count is at least twice the lower. The same `challenging` count is the
denominator of the responsiveness score in `src/scoring.py`.

### Evidence

Episode `d9OlQlzRbf4` (V politike, Braňo Král, Juraj Blanár, Michal Šimečka),
corrected transcript `data/transcripts/d9OlQlzRbf4.corrected.txt`, report
`data/reports/d9OlQlzRbf4.json`.

The report says Šimečka received 21 substantial questions and Blanár 10.
Speech time is level: Blanár 35.1% of words, Šimečka 34.0%. A full read of the
corrected transcript puts distinct substantive questions at about 16 for
Blanár and 11–12 for Šimečka. The 21 : 10 line is the detector, not the
debate.

Šimečka's count is inflated:

- `00:07` "kto z nich už dozrel?" closes the opening monologue, before the
  guests are introduced. No vocative, so the next guest (Šimečka) is the
  addressee. The same monologue also asks "v čom sú Galko a Nagy menej
  konfliktní…?"; only the last `?` is kept.
- The live opening, `03:25` "povedzte dôvody", has no `?` and is absent.
- Repeats of one demand each become their own challenging item: Slovak
  soldiers after a peace (`29:09`, `30:37`, `31:20`), the Ukraine loan and
  guarantees (`41:56`, `42:30`, `43:03`), Democrats' money (`01:07:06`,
  `01:07:14`, `01:07:16`), Gubík (`01:08:57`, `01:09:12`).
- `31:13` "je v Poľsku cvičenie?" is a setup. Král states the fact himself in
  the next line.
- `36:15` "Prečo, pán, nikto si hovorí, že si hovoria?" is ASR debris. The
  real probe in that stretch (EU not at the table, `36:20`) has no `?`.
- `43:42` "Takže prečo len považujete?" is a broken close. The same second he
  moves the show to domestic politics.

Blanár's count misses questions the transcript shows him answering, because
the `?` was not transcribed:

- `06:33` why the protocol with Russia commits Slovakia to keep taking Russian
  oil and gas.
- `27:35` why Slovakia was only an observer at the coalition of the willing.
  He answers "Na to mám veľmi jednoduchú odpoveď."
- `33:25` whether a Smer government should stay out of the multinational
  security architecture. Distinct from the invitation question at `32:19`,
  which does have a `?` and was counted.
- `39:08` whether Slovakia can run a full foreign policy outside those formats
  while bound by the EU and NATO. Král says "legitímne sa vás pýtam".
- `52:01` whether Taraba is negotiating for another Hlas MP, as Kuffa claimed.
  Answer: "Nemám o tom žiadne informácie."
- `01:00:20` whether changing electoral law ten months before an election,
  with 76 MPs, is acceptable. The counted line at `01:00:05` is the fragment
  "Hovoril, nie je realita, hej?".
- `01:02:41` "Stihne sa to?" and "Viete to garantovať?" sit in a turn whose
  last qualifying span is "Ako to máte premyslené?", labeled `open`, so the
  yes/no never enters the substantial count.

### What a fix has to get right

Detection cannot be the character `?` on one ASR line. A fix has to see a
question whose mark was dropped, refuse a monologue and a garbled fragment
that merely contains `?`, and avoid counting an immediate repeat of the same
demand as a new substantial question. The balance sentence and the
responsiveness denominator both inherit this list.

## 2. Incivility has no vulgarity check

Incivility is an LLM judgment. Nothing in the pipeline scans the transcript
for obscene wording. A vulgar line stays out of the report unless the model
decides it is one of the norm violations named in the prompt.

### Mechanism

`Civility` in `src/agents.py` tells the behavioral analyst to penalize only
personal insults, contempt or dehumanization, bad-faith interrupting, lies
used to demean, and condescension aimed at silencing. The same text says not
to penalize assertiveness, directness, or strong disagreement. Vulgar or
obscene wording is not on either list.

The critic is told to preserve that civility assessment and to apply the same
discourse-norm rule. `validate_evidence_list` then drops an incivility item
whose quote is not in the transcript. It never adds a line the model omitted.
`src/scoring.py` publishes `incivility_count` as the length of that list and
turns `civility.score` into the civility discipline (weight 20%).

### Evidence

Same episode, `d9OlQlzRbf4`. Šimečka says, in crosstalk around `42:57`:

- "robí Nemecka, že sa z neho nepokaká"
- "chcem raz počuť slovenského premiéra, že sa nepokaká z Vladimíra Putina. alebo vás."

His incivility list is "kolaborant" and talking over Blanár. "Nepokaká" is
absent. The quote is in the corrected transcript, so validation did not remove
it. The model never proposed it.

"Bliekať" did land, on Blanár: "dopovedzme sa, lebo vy idete bliekať." That
sentence is contempt aimed at the opponent, which the prompt does name.
"Nepokaká sa z Putina" is a vulgar idiom of fear, aimed at Merz and at the
prime minister, inside a broken crosstalk line. Under the written rule it is
sharp political speech, so the model left it out.

### What a fix has to get right

Obscene wording has to be caught even when it is an idiom about a third person
and even when the sentence is split by crosstalk. A fix cannot rely on the
model noticing a word the prompt never names. The civility score and
`incivility_count` both inherit whatever the model happens to list.

## 3. An accusation on a `(cez seba)` line does not score

Overlap separation keeps both speakers and marks the overlap `(cez seba)`.
The accusation guard then refuses to let a False or Misleading verdict rest
on those lines. A True verdict is left alone. In a debate where the sharp
claims are shouted, the penalty disappears and the accurate claim stays.

### Mechanism

`enforce_accusation_support` in `src/validation.py` looks for the quote only
on lines whose speaker matches and whose `crosstalk` flag is false. If the
quote does not ground there, a False or Misleading verdict is downgraded to
Unverified and its severity is cleared. Unverified claims do not move the
truthfulness score. The overlap spec says this on purpose: recovered lines
are low-trust.

### Evidence

On the seven debates above, 45–58% of lines are `(cez seba)`. Because those
lines are short, the word share is lower: 25% in `d9OlQlzRbf4`, 22% in
`628197`, 18% in `629515`, 15% in `La4bbrF2xPE` and `2Tff9TsvblA`, 14% in
`ahTOY653XYc`, 7% in `FwAsKj4EtME`.

`d9OlQlzRbf4` fact on the postal vote. Blanár says on a clean line at
`01:00:55`: "73 000 požiadalo, viete, koľko odovzdalo? 53 000." The next line
is `(cez seba)`: "48-tisíc." The stored quote stitches them with an ellipsis.
The checkers called it Misleading (official ballots cast were about 58 779).
The guard then downgraded it to Unverified, "nepotvrdené priradenie rečníka",
and cleared the timestamp. The same speaker's clean claim that unemployment
is 3.8% and the lowest ever stayed False, because that sentence is one
non-overlap line.

### What a fix has to get right

Low trust for a separated line is earned when the words themselves are
uncertain. A number spoken on a clean line cannot lose its verdict because a
later overlap line was stitched into the same quote. True and False have to
face the same attribution rule.

## 4. A checked claim dies when its quote is not one span

Interpretation rewrites the reading before the checkers run. `validate_facts`
runs after them and deletes the fact when `quote` is not one contiguous span
of the transcript. A sentence split by overlap separation, or a quote written
as a polished sentence instead of the spoken fragments, is reported as an
ungrounded hallucination.

### Mechanism

`quote_grounded` accepts an exact normalized substring, a fuzzy match of one
span, or an ellipsis join whose parts each match. It does not join two
consecutive lines of the same speaker when a speaker label or a `(cez seba)`
line sits between them. The removal note prints the claim text, so a deleted
real claim looks the same as a fabricated one.

### Evidence

`d9OlQlzRbf4`. Šimečka says at `11:42`, clean line, "od apríla ste nebol",
and at `11:46`, `(cez seba)`, "na zasadnutí európskych ministrov zahraničných
vecí". Interpretation rewrote that claim and added the EU council qualifier.
The checkers reached False. Validation then removed it: quote not found.
The growth figure is the same shape. Clean line `45:18` is only "0,3".
"V minulom" is on the overlap line before it. The sentence "Hospodársky rast
Slovenska v minulom roku (2025) dosiahol úroveň 0,3 %" was removed. Blanár's
"3,8" on one clean line was checked and scored False.

`628197` removed 15 claims the same way and kept 15. Two of the deleted ones
are spoken on clean lines in other words: "my sme mali 568 starostov a vy 30"
(`52:44`) and "každej jednej priemernej rodiny zobrali 4 500 euro" (`01:04:40`).
The stored claims were fuller sentences ("Hlas won the municipal elections
with 568 mayors", "Fico's government took 4 500 from a family") and the
quotes did not match.

Across the seven debates, interpretation itself is doing the job it was
added for. The notes record `added_qualifier`, `dropped_qualifier`,
`changed_metric`, and `wrong_referent` (12 rewrites in `FwAsKj4EtME`, 9 in
`La4bbrF2xPE`, 7 in `ahTOY653XYc`). Those rewrites survive only when the
quote is still one span.

### What a fix has to get right

A claim the interpreter has already tied to spoken fragments cannot be
deleted because those fragments are on two lines. The removal note has to
distinguish a quote that matches nothing from a quote that matches only
after the lines are joined.

## 5. The interruption count is blank on the debates that are all interruptions

### Mechanism

`transcript_speaker_stats` counts an interruption only when at least half the
lines end with `.`, `!`, or `?`. Below that, the proxy is not computed,
because ASR punctuation is too noisy. Overlap separation adds many short
lines that do not end with a mark, so the debates with the most recovered
overlap are the ones that fail the test.

### Evidence

All seven debates are under the cutoff, and none published the proxy:
`d9OlQlzRbf4` 28% of lines punctuated, `629515` 28%, `La4bbrF2xPE` 31%,
`2Tff9TsvblA` 33%, `628197` 33%, `ahTOY653XYc` 34%, `FwAsKj4EtME` 44%.
`d9OlQlzRbf4` has 517 overlap lines out of 896. The published moderator
audit has word shares and the question-balance sentence, and no interruption
numbers. Guest word shares in that debate are level once the opening
monologue is out (Blanár 50.7%, Šimečka 49.2%).

### What a fix has to get right

The count has to use the overlap lines, which are the interruptions, instead
of going silent when those lines lack a final mark.

## 6. The scoreboard never sees a claim the extractor did not emit

The funnel starts at `extracted`. A number spoken in the debate and never
turned into a claim is not `non_empirical`, not `dropped_by_selection`, and
not `removed_ungrounded`. Truthfulness is then a score over whatever the
model happened to write down.

### Mechanism

The extractor is told to emit empirical claims and to rate `consequence`
1–5 against the briefing's disputes. `select_claims` checks a claim only
when `consequence >= 3` (`config.py`), plus a per-speaker floor.
`checkability` other than `empirical` is excluded. In all seven debates
`non_empirical` is 0: nothing extracted was called an opinion or a
prediction. Claims the model rates 1 or 2 are named in one truncated
`critic_notes` line and then disappear from the facts and from the score.

### Evidence

`d9OlQlzRbf4` extracted 12 claims and dropped none for low consequence.
Blanár's answer to "we are isolated" is not among them and is not in the
removal notes: "23 krajín z Európskej únie, v rámci 27 som navštívil. ...
138 návštev v 59 krajinách" (`27:19`). The SPP take-or-pay contract and the
arbitration risk appear only as a briefing glossary line that was dropped.
The scored foreign-policy facts are the ones the model picked (64 MPs,
eight Lavrov meetings, weapons exports, the 200 billion LNG figure).

`ahTOY653XYc` extracted 15. "na tom MIRRI teraz nakúpili pozemky za 23
miliónov eur" (`31:14`) is not in the facts or the notes.

`628197` did extract "20 000 ľudí" dead from COVID management and then set
`consequence` to 2, so it was not checked. The same note shelves the claim
that the coalition has only one mayor in the big regional cities. The
long statistics that follow (889 candidates, 84 for PS, 63 %, 2 345 local
councillors, 576) were never extracted. "568 starostov" was extracted and
later removed as an ungrounded quote (finding 4).

`La4bbrF2xPE` shelved, at consequence 2, "Od začiatku vojny na Ukrajine
bolo zavraždených 650 ukrajinských..." along with nine other claims.

### What a fix has to get right

The funnel needs a denominator from the transcript, not from the
extractor. A concrete number used as a rebuttal or an attack cannot depend
on the same model first deciding it is worth emitting and then rating it
3 or higher.

## 7. Speech tactics are printed and then ignored by the score

The behavioral section lists strawmen, whataboutism, and labeling. The
manipulation discipline, 25 % of the fair-play score, does not read that
list. A reader of the report treats those findings as fouls. The number
does not.

### Mechanism

`src/scoring.py` builds the manipulation score from two lengths only:
`len(manipulation)` at 8 points and `len(logical_fallacies)` at 6 points,
per 1 000 words. `speech_tactics` is not in that sum. An unquoted fallacy
still counts (finding 2's validation keeps an entry that contains no
quote). A tactic written with a quote counts as zero.

### Evidence

`d9OlQlzRbf4`. Blanár's tactics are labeling the opponent's argument as
propaganda, the strawman that Šimečka would send the Slovak army to
Ukraine, and whataboutism about other leaders meeting Lavrov. His
`manipulation` list is empty. His two fallacies, the family attack and a
false equivalence with Nazi Germany, are what the score uses. Šimečka's
loaded language ("kolaborant") is filed as a tactic and, separately, as
incivility. The tactic line itself adds nothing.

Across the seven debates the same split holds. `628197`: both speakers
have 4 tactics, 0 manipulation, 3 fallacies. `2Tff9TsvblA`: 3 tactics
each, 0 manipulation. The published detail line names only "manipulácie"
and "logické chyby".

### What a fix has to get right

A distortion the report already describes, with a quote, has to move the
same score as a one-line fallacy label. Printing it only in
`speech_tactics` leaves the sharpest move in the debate out of the 25 %
weight.

## 8. A finished answer under 15 words counts as no answer

`classify_questions` forces `interrupted` whenever the answer window has
fewer than 15 words. The guest can have finished the sentence. The
responsiveness denominator then drops the question, so a clear yes and a
short evasion both disappear.

### Mechanism

In `src/questions.py`, `MIN_ANSWER_WORDS` is 15. After a candidate is
labeled `challenging`, `classify_questions` sets `outcome` to
`interrupted` when `answer_words` is below that, and does not read the
model's outcome. `answer_words` is the addressee's words until the next
moderator line that itself passes `_questions`. One follow-up cuts the
window to a single sentence.

`src/scoring.py` sets the responsiveness denominator to challenging
questions minus interrupted ones. An interrupted question is not an
answer and not a dodge.

### Evidence

`625729` (O 5 minút 12, povolebné vydanie), corrected transcript
`data/transcripts/625729.corrected.txt`, report
`data/reports/625729.json`. At `32:12` the moderator asks Milan Uhrík
whether he would give up his European Parliament seat. He answers
"jednoznačne áno, ja to hovorím stále." (6 words). The audit stores
`interrupted`. His responsiveness line is 2 substantial questions, 1
interrupted, 0 dodges: the yes is the question removed from the
denominator.

`kY3l9NRgLg4` (Na telo, Matúš Vallo, Jozef Ráž). At `05:07` Karolína
Lacová asks "Máte záujem aj o hlasy konzervatívneho voliča?" Vallo
answers at `05:17`, one finished sentence, "Ja mám záujem o hlasy
Bratislavčanov, ktorí vidia, kde mesto posúvame." (11 words). Stored
outcome is `interrupted`. The score says 15 substantial questions, 1
interrupted.

`617000` (O 5 minút 12, Matúš Šutaj Eštok, Milan Majerský). At `01:06:25`
two challenging questions are cut by the next `?` and forced to
`interrupted`: "Ako sa to bude, pán minister, riešiť?" (11 words, he
talks about not paying pensions) and "hovorím vyrovnaného rozpočtu?"
(12 words, "To je technikália."). Neither is a cutoff. His
responsiveness line is 16 substantial, 2 interrupted, 6 dodges. The two
evasions are not in the dodge mass. The following question, "či dodrží
takýmto spôsobom aspoň formálne ten záväzok?", keeps the long answer
(493 words) and is the one scored as dodged.

The same force still runs where overlap separation is on.
`d9OlQlzRbf4` at `01:07:14`: "Majú peniaze na to?" and the answer on the
next line is "áno" (1 word), stored as `interrupted`.

### What a fix has to get right

A finished short answer has to count as answered. A short evasion has
to count as a dodge. A fragment the next speaker cuts off can still be
interrupted. The word count cannot be the test, because the answer
window already ends at the next question.

## 9. An accusation is cleared by an edit that does not decide it

`enforce_accusation_support` downgrades False and Misleading to
Unverified when an applied transcript edit on the matched line is
"risky". A split of a different sentence, or a capitalisation fix
inside the quote, is enough. The quoted proposition can be intact.
Unverified does not move truthfulness. A True verdict on the same line
is not put through the test.

### Mechanism

In `src/validation.py`, `_edit_is_risky` returns true for every
`split_turn` on the matched line, before it checks whether the split
text is in the quote. Any other edit is risky when the corrected text
sits inside the quote and it is a proper noun, overlaps a name in
`risky_words`, or changes the set of capitalised tokens. A spelling
fix of "KDh" to "KDH", or "Slovenku" to "Slovensku", changes that set.
`transcript_edits` is every applied edit on the line the quote matched,
so a long turn donates splits of other sentences to the fact.

The downgrade note is "verdikt závisí od opravy prepisu". The branch
runs only for False and Misleading.

### Evidence

`617000`. Eštok at `01:02:42`: "Zvýšenie platov pre policajtov máme v
programovom vyhlásení vlády." The checkers called it Misleading (the
programme does not contain the flat 200-euro rise). The only risky edit
on that line is a `split_turn` of the moderator's "O koľko?", which is
not in the quote. The verdict was downgraded to Unverified.

Same episode, `42:48`. The quote is the Dzurinda / ČEZ passage ("sa
odprivatizovali všetky strategické podniky" … "spätnom odkúpení podielu
z ČEZ-u"). The checkers called it Misleading. The risky edits are
"KDh" to "KDH" inside the quote, and a `split_turn` of the word
"Budete". The downgrade cleared it. His truthfulness line is 9 checked
and 8 unverified; nine notes in that report are this downgrade.

`kY3l9NRgLg4`. Ráž at `22:30`: "za 15 rokov v tomto meste sa zdvojnásobil
počet áut." Misleading, then Unverified. The only risky edit is a
`split_turn` of "Môžete", not in the quote. Vallo at `48:15`, the claim
that the number of people at risk of poverty rises every year: the
quote contains "za posledné štyri roky každý rok rastie na Slovensku
ľudí". A spelling fix "Slovenku" to "Slovensku" is risky because the
capitalised token changes, and a `split_turn` of an unrelated fragment
("Radá by som, radá by so cihla.") is risky on its own. The sourced
Misleading verdict was cleared.

The same branch is still in the later reports. `La4bbrF2xPE` at
`58:42`: the only risky edit on Plevíková's Financial Times quote is
"financial times" to "Financial Times". The verdict was downgraded.
`628197` and `629515` each have one note with the same reason.

### What a fix has to get right

An edit clears an accusation only when the corrected span is inside the
quote and the proposition would change if the edit were refused. A
split of another sentence, and a capitalisation or spelling fix that
leaves the proposition standing, cannot. True and False have to face
that test on the same quote.

## 10. Nothing scores who won the argument

The scoreboard names a fair-play winner. It never asks who was more
convincing: who carried the exchanges, on the arguments, without the
win resting on a foul. A speaker can lose the debate on the merits and
still lead the number.

### Mechanism

`src/scoring.py` builds the final score from four weights only:
truthfulness 40 %, manipulation 25 %, responsiveness 15 %, civility
20 %. The winner is the higher of those means when the lead is at
least 5 points. The method note states the limit in words: this is a
fair-play index of accuracy and fouls, not a measure of who persuaded
the audience.

None of the four is an exchange. Truthfulness scores checked claims
one by one. Manipulation counts fouls per 1 000 words. Responsiveness
counts dodges per challenging question. Civility is the model's 0–10.
A rebuttal that answers the other speaker's point, a concession, or a
challenge the other speaker never meets does not become its own
result. `speech_tactics` can describe the move (finding 7) and still
add nothing here.

### Evidence

`617000`. Majerský's published score is 93.5. Eštok's responsiveness
line is 6 dodges and 2 partial answers out of 16 substantial
questions, and his truthfulness line is 9 checked claims with 1 false
and 1 misleading. The verdict names Majerský because those rates are
better. It does not say whether, on the exchanges themselves (Russia
as a threat, the cameras, the transaction tax, the deficit), one
speaker's argument stood and the other's did not.

`kY3l9NRgLg4`. Vallo leads at 91.4. Ráž's line is 7 dodges out of 19
substantial questions and 4 misleading claims out of 19 checked. At
`08:27` Ráž puts a figure against Vallo's debt story: the debt rose
from 186 million in 2023 to 260 million, and interest from 400 000 to
6.4 million. Vallo's reply at `10:14` leaves the city figures and
moves to the national debt. The score can record a dodge and, if the
figures were checked, a verdict. It cannot record that this exchange
was won or lost.

### What a fix has to get right

A fifth discipline has to score the exchanges: who met the other
speaker's point, who conceded, whose argument was left standing. The
win has to be on the argument. An interruption, an insult, or a
checked false claim stays in manipulation, civility, and
truthfulness. The fair-play index stays what it is. The new number
must not treat the politer speaker, or the one with fewer checked
errors, as the one who won the debate.
