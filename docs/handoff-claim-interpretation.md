# Handoff: spec for a claim-interpretation step at extraction

Date: 2026-11-05. Task for the new chat: write a design spec (not code) for an
interpretation step at claim extraction. Suggested output path:
`docs/superpowers/specs/2026-11-05-claim-interpretation-design.md`, in the style
of the existing specs in that folder. Use the brainstorming skill first, then
the writing-plans skill only after the spec is approved.

## Why this exists

The fact checker often refutes a claim the speaker never made. A prior session
audited all 62 False/Misleading verdicts in the 15 reports produced by the
current pipeline (620752 onward). About 15 looked wrong, about 14 more were
doubtful. Failure patterns:

1. The claim is reworded at extraction and the verdict is judged against the
   rewording (about 10 cases). Examples: Drucker said schools "dostávajú
   informácie", extracted claim added "automatically" (9iWrH8dOX9k#6).
   Šimečka said his mother "sa nedopustila trestného činu", extracted as "nie
   je obvinená" (mcsMbNlpsRw#26). Taraba's "prvý minister odvolaný za to, že má
   výsledky" lost its qualifier (ta3-1074913#0).
2. Missing evidence turned into an accusation ("no vote record found" -> False).
3. Invalid inference ("rose last month" used against "historically lowest").
4. Verdicts contradict each other across or within reports.
5. Pedantic Misleading verdicts.

Worked example, VW claim (`data/reports/Oo4HPBwi62g.json` fact #12, log
`data/reports/run_Oo4HPBwi62g.log`): Viskupič said Bratislava VW "prehráva
internú súťaž" for new models in the last 3 years (about allocation of new
models by the concern). The extractor's one-line `context` field said the claim
"týka sa získania nových modelov áut do výroby ... 2023 až 2026" (about
production start). Checkers build queries from claim + quote + `context`, never
see the transcript, and treat `context` as authoritative. They proved that
Passat/Superb/Q9/Cayenne started production (decided earlier, or platform
continuations) and marked the claim False.

## What is already done (uncommitted, 385 tests pass in `.venv`)

- `SubFact` / `SubFactStatus` (confirmed, refuted, distorted, not_found) in
  `src/agents.py`; `accusation_backed` in `src/reconcile.py` lets False stand
  only with a refuted sub-fact and Misleading only with a refuted or distorted
  one, cited from a surviving source. Applied to first-pass sides and the
  manager. Not yet exercised on a real run.
- `_grounded_prompt` in `src/agents.py`: the search tool returns facts only,
  never a verdict.
- `src/fidelity.py`: downstream gate (flag `fidelity_enabled`). Re-reads each
  False/Misleading with +-4 transcript lines and sibling verdicts, downgrade to
  Unverified only. Wired in `run_analysis` after `enforce_accusation_support`.
- Gold set `data/eval/fidelity_gold.json` (62 labelled accusations: 15
  downgrade, 33 keep, 14 doubtful), scored by `python -m src.eval fidelity`
  (result in `data/eval/fidelity_result.json`). Gate result: 12/15 wrong ones
  downgraded, 1/33 sound ones wrongly downgraded, 9/14 doubtful downgraded.
  Cost about $0.62 and 66 minutes (Vertex 429 backoff).

## The three misses the gate cannot fix (reason for this spec)

The gate takes the rationale's findings as given, so it cannot see that the
checker researched the wrong thing. Only a better starting point fixes these.

- `ta3-1074913#9` (Šimečka, 09:04): spoke about the transaction-tax exemption
  for živnostníci ("zrušenie pre živnostníkov", it passed in Sept 2025; see
  617000#14 and -H9VRLRwdrI#16). Extracted as "Zrušenie transakčnej dane prešlo
  v parlamente hlasmi opozície a SNS", checker refuted full abolition.
- `2898725#4` (Karas, 20:21): "za tie 3 konsolidačné balíky ... sa vytvoril
  celkový dlh o 30 mld. vyšší". Manager flipped Unverified to False/fabrication
  using a 7.4 bn package total and a cumulative-government debt figure.
- `623275#17` (Remišová, 50:05): "všetky európske peniaze, ktoré sme vyrokovali
  my na roky 2021 až 2027 ... 24 mld". "my" (the government) was read as her
  ministry only.

## Current architecture, relevant spots (src/agents.py unless noted)

- `ExtractedClaim` model: fields `claim`, `quote` (verbatim, grounded against
  transcript), `context` (one sentence, lossy, binding), `time_reference`,
  `time_window`, `salience`, `consequence`, `checkability`, `category`.
- `build_extract_crew` task `t_extract`: sees the whole transcript, behavioral
  analysis as context, and the briefing via `_importance_block`. Standalone
  retry `_extract_standalone` clears task context.
- Checking: `build_check_crew` (grounded checker over all claims plus one
  specialist per category). `_check_task_description` embeds `_claims_json`
  (the ExtractedClaim dump) and `_CHECK_RULES`, which says to build queries from
  claim, quote and `context` and never add entities from memory.
- `build_manager_crew` (up to 3 rounds; rounds 2-3 only see escalated claims,
  no sibling claims) and `apply_manager_reviews` in `src/reconcile.py`.
- `src/selection.py` selects claims (consequence threshold, per-speaker floor,
  fuse). `src/fidelity.py` has `transcript_window` that can be reused.
- Briefing (`src/briefing.py`) is background only, never evidence. Claim text
  is Slovak in output.

## Constraints and prior decisions to respect

- `docs/factcheck-quality-spec.md` already planned a per-claim research loop
  with an `interpretation` and a separate adjudicator, but it was never built.
  The new spec should say how it relates (a smaller step toward it, or a
  replacement of that piece), not duplicate it.
- The adjudicating side must not receive the briefing's factual assertions;
  interpretation must not become a channel for background facts or prior
  knowledge to act as evidence.
- Keep provenance enforcement, `quote` grounding, and the fidelity gate as a
  backstop.
- Offline tests, TDD, `.venv/bin/python -m pytest`. Python system interpreter
  lacks deps.
- Cost: the extractor already runs once per debate with the full transcript;
  extra fields are cheap, extra per-claim calls are not.

## Questions the spec should settle

- Which fields: e.g. `interpretation` (the exact proposition, keeping the
  speaker's qualifiers, resolving "my/oni/to" referents), `not_asserted`,
  `refutation_would_be`, `related_claim_ids`, a transcript window per claim.
- Does the claim text itself get written from the interpretation, or stay as is
  with interpretation beside it? How do checkers weigh the three (claim, quote,
  interpretation) when they disagree?
- Self-check at extraction: a second pass that compares each claim text with
  its quote and window and flags added or dropped qualifiers.
- Cross-claim consistency (e.g. #9 above depends on other claims and debates):
  is related-claim context enough, or is a debate-level fact table needed?
- Manager rounds 2-3: pass sibling claims and verdicts.
- How the gate and the sub-fact rule interact with the new field.
- Evaluation: use `data/eval/fidelity_gold.json`. Success means the 3 misses
  get a correct reading with no new wrongly flagged keep cases. Note a full
  pipeline rerun is needed since the gold set replays stored rationales only,
  so the spec must define a cheaper replay (re-extract plus re-check a handful
  of claims) for these cases.
- Rollout: flag, default, and what happens to stored reports.
