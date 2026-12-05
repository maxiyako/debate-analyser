# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
source .venv/bin/activate            # Python 3.11 venv; system dep: ffmpeg
python main.py --url "<stvr|ta3|youtube url>" --debate-date 2026-10-06 \
  --guests "Name A;Name B" --moderator "Name"   # full pipeline
python main.py --url "..." --skip-agents        # ingest + transcribe only
python main.py --url "..." --transcript data/transcripts/<id>.txt --episode-id <id>  # skip download/ASR
./run_batch.sh                                  # hard-coded list of STVR episodes

pytest                                          # all tests (pytest.ini: pythonpath=., testpaths=tests)
pytest tests/test_questions.py::test_name -x    # single test
```

No lint/format config is checked in (`.ruff_cache` exists locally; ruff is not in `requirements.txt`).

Offline eval harness (`src/eval.py`, click group, run as `python -m src.eval <cmd>`): `rejudge`, `guard-replay` (no LLM), `questions-replay`, `interpret-replay`, plus fidelity and overlap gold-set commands. They replay stored `data/reports/*.json` / `data/transcripts/*` and write to `data/eval/`. Live-LLM commands cost Vertex money.

## Configuration

`config.py` `Settings` (pydantic, loaded from `.env`; see `.env.example`) is the single source of truth. Vertex/Gemini needs `gcloud auth application-default login` plus `GCP_PROJECT_ID`; diarization needs `HUGGINGFACE_TOKEN`.

Several features are **feature-flagged off by default** and gated on an eval passing before being turned on: `question_extract_enabled`, `interpretation_enabled`, `judge_enabled`, `overlap_separation_enabled`. `briefing_enabled` and `fidelity_enabled` default on. Check the flag before assuming a code path runs in a real report.

## Architecture

`main.py` is a thin click orchestrator; logic lives in `src/`. Flow:

1. **Ingestion** (`src/ingestion.py`, `src/sources/{stvr,ta3,youtube}.py`) → 16 kHz mono WAV. Episode ids: STVR/YouTube native id, ta3 as `ta3-<article id>`.
2. **Transcription** (`src/transcription.py`, `src/overlap.py`) — Pyannote diarization + Slovak Whisper (windowed with overlap dedupe). Output `data/transcripts/<id>.txt`, lines tagged `[Speaker]`. Overlap speech stays marked `(cez seba)`.
3. **Speaker map** (`src/speakers.py`) — resolves `Speaker A` labels to real names via heuristics plus one validated LLM call. An uncertain map must degrade scoring, never guess names. Speaker names may not contain `[` or `]` (transcript grammar).
4. **Correction** (`src/correction.py`) — LLM proposes edits; code applies only if numbers, negation and content words are invariant.
5. **Agents** (`src/agents.py`, ~2.5k lines, CrewAI on Vertex Gemini) — behavioral analyst, moderator auditor, claim extraction → selection (`src/selection.py`) → optional interpretation (`src/interpretation.py`) → grounded checkers (Google Search grounding, ŠÚSR DATAcube in `src/tools_susr.py`, allowlisted Slovak sources) → manager review rounds → evidence judge (`src/judge.py`) → fidelity gate (`src/fidelity.py`) → chief critic. `src/briefing.py` researches political context first. `src/llm.py` / `src/schema_repair.py` wrap structured generation.
6. **Deterministic layer** — `src/questions.py` (question audit), `src/validation.py` (quote/source validation, accusation guard), `src/reconcile.py`, `src/scoring.py` (fair-play scoring, `scoring_status` may be degraded → no winner), Facebook post generation. Code, not the LLM, has the final say on verdicts and scores.

Outputs: `data/reports/<id>.json` (Pydantic models in `src/agents.py` / `src/report_models.py`), `data/posts/`. Design rationale and observed failures: `docs/improvements.md` (numbered findings), `docs/factcheck-quality-spec.md`, `docs/verdict-improvement-spec.md`, `docs/superpowers/{specs,plans}/`.

`reel_generator/` and `facebook-carusel-kit/` are separate side tools for rendering social posts from reports; they are not part of the analysis pipeline.

## Conventions

- Prompts and user-facing output are Slovak; code and comments are English.
- LLM output is treated as untrusted: anything an LLM proposes is validated or grounded in code (quote must exist in the transcript, edits must preserve invariants) before it lands in a report.
- New behaviour goes behind a `Settings` flag with an eval-replay command in `src/eval.py` and tests in `tests/` before it is enabled.
