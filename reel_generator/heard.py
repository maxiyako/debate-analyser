"""Retiming captions from a transcript of the clip that will actually play.

Proportional timings follow the debate transcript, which starts each turn on a
coarse stamp. A reel that begins inside the first word then shows that word
while the audio is already on the next one. Hearing the clip and dropping any
word that started before the cut removes the shift.

Fast path is mlx-whisper. When that package is absent, the same word clock
comes from the local transformers Whisper (the analyzer model on disk). A word
timestamp often includes the pause before the voice, and silence gets
hallucinated tokens, so each word is trimmed to the samples that are actually loud.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from pathlib import Path

from reel_generator.align import Word, _extract_wav
from reel_generator.timeline import ReelWindow, find_quote_span

logger = logging.getLogger(__name__)

HEARD_MODEL = "mlx-community/whisper-large-v3-turbo"
_TOKEN = re.compile(r"\w+", re.UNICODE)
_SPEECH_FLOOR = 0.02
_HF_LANGUAGE = {"sk": "slovak", "cs": "czech", "en": "english"}
_PIPE = None


def transcribe_span(
    media: Path,
    start: float,
    end: float,
    work_dir: Path,
    language: str = "sk",
) -> list[Word]:
    wav = _extract_wav(media, start, end, work_dir)
    try:
        payload = _mlx_transcribe(wav, language)
    except ImportError:
        logger.warning(
            "mlx_whisper is not installed. Hearing the clip with the local Whisper model."
        )
        payload = _transformers_transcribe(wav, language)
    return trim_to_speech(words_from_transcript(payload, start), wav, start)


def _mlx_transcribe(wav: Path, language: str) -> dict:
    import mlx_whisper

    return mlx_whisper.transcribe(
        str(wav),
        path_or_hf_repo=HEARD_MODEL,
        word_timestamps=True,
        language=language,
        verbose=False,
        condition_on_previous_text=False,
        temperature=0.0,
    )


def _local_whisper_id() -> str:
    env = os.environ.get("WHISPER_MODEL_ID", "").strip()
    if env:
        return env
    candidate = Path(__file__).resolve().parents[1] / "models" / "whisper-large-v3-sk"
    if candidate.is_dir():
        return str(candidate)
    return "kinit/whisper-large-v3-sk"


def _transformers_transcribe(wav: Path, language: str) -> dict:
    """Word timestamps from the Slovak Whisper already on disk.

    CPU on purpose. The same pass on MPS stalled once the buffer got past
    about 15 seconds, and a finished CPU pass is what the captions need.
    """
    global _PIPE
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    if _PIPE is None:
        model_id = _local_whisper_id()
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, dtype=torch.float32, low_cpu_mem_usage=True
        )
        model.to("cpu")
        model.eval()
        _PIPE = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            dtype=torch.float32,
            device="cpu",
        )
        logger.warning(
            "Hearing clips with %s on CPU. Word timestamps take a few minutes per reel.",
            model_id,
        )
    hf_language = _HF_LANGUAGE.get(language, language)
    return _PIPE(
        str(wav),
        return_timestamps="word",
        generate_kwargs={"language": hf_language, "task": "transcribe"},
    )


def words_from_transcript(payload: dict, offset: float) -> list[Word]:
    """Absolute word times. Accepts mlx segments or a transformers chunk list."""
    words: list[Word] = []
    chunks = payload.get("chunks")
    if chunks:
        for chunk in chunks:
            stamp = chunk.get("timestamp") or (None, None)
            text = str(chunk.get("text") or "").strip()
            if not text or stamp[0] is None:
                continue
            start = float(stamp[0])
            end = float(stamp[1]) if stamp[1] is not None else start + 0.3
            if end <= start:
                end = start + 0.08
            words.append(Word(text, start + offset, end + offset, ""))
        return words
    for segment in payload.get("segments") or []:
        tokens = segment.get("words") or []
        if not tokens and segment.get("text"):
            tokens = [
                {
                    "word": segment["text"],
                    "start": segment.get("start", 0.0),
                    "end": segment.get("end", 0.0),
                }
            ]
        for token in tokens:
            if "start" not in token or "end" not in token:
                continue
            text = str(token.get("word") or "").strip()
            if not text:
                continue
            words.append(
                Word(
                    text,
                    float(token["start"]) + offset,
                    float(token["end"]) + offset,
                    "",
                )
            )
    return words


def trim_to_speech(
    words: list[Word],
    wav: Path,
    origin: float,
    floor: float = _SPEECH_FLOOR,
) -> list[Word]:
    """Drop tokens that sit in silence, and start each word when the voice does.

    Whisper's first timestamp often covers the pause before the word, so the
    highlight lights up while nobody is talking. `origin` is the absolute time
    of sample 0 in `wav`.
    """
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(str(wav), dtype="float32")
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    hop = max(1, int(0.02 * sr))
    kept: list[Word] = []
    for word in words:
        a = int(round((word.start - origin) * sr))
        b = int(round((word.end - origin) * sr))
        a = max(0, min(len(audio), a))
        b = max(a, min(len(audio), b))
        span = audio[a:b]
        if span.size == 0:
            continue
        loud_from = None
        loud_to = None
        for index in range(0, len(span), hop):
            piece = span[index : index + hop]
            rms = float(np.sqrt(np.mean(np.square(piece))))
            if rms >= floor:
                if loud_from is None:
                    loud_from = index
                loud_to = index + len(piece)
        if loud_from is None or loud_to is None:
            continue
        start = word.start + loud_from / sr
        end = word.start + loud_to / sr
        if end - start < 0.04:
            end = start + 0.04
        kept.append(Word(word.text, start, end, word.speaker))
    return kept


def snap_window(
    reel: ReelWindow,
    quote: str,
    heard: list[Word],
    *,
    lead: float,
    tail: float,
    lock_end: bool,
    max_span: float = 24.0,
    question_keep_s: float | None = None,
) -> ReelWindow:
    """Move the clip onto the words that were actually spoken.

    `lock_end` keeps a dodge running through the next turn. Only the start
    slides onto the heard question.
    """
    span = find_quote_span(heard, quote)
    if span is None:
        return reel
    spoken_at = heard[span[0]].start
    quote_words = max(8, len(_TOKEN.findall(quote)))
    last = min(len(heard) - 1, span[0] + quote_words - 1)
    spoken_end = heard[last].end
    start = max(0.0, spoken_at - lead)
    if lock_end:
        end = max(reel.end, spoken_end + tail)
        stamp = max(reel.stamp_at, spoken_at)
        if stamp < start:
            stamp = spoken_at
        if question_keep_s is not None:
            start = max(start, stamp - question_keep_s)
            if start > stamp - 0.35:
                start = max(0.0, stamp - 0.35)
        flag_end = reel.flag_end if reel.flag_end > stamp else end
        return ReelWindow(start, end, stamp, flag_end)
    end = spoken_end + tail
    if end < spoken_at + 3.0:
        end = spoken_at + 3.0 + tail
    if end - start > max_span:
        end = start + max_span
        spoken_end = min(spoken_end, end)
    return ReelWindow(start, end, spoken_at, spoken_end)


def captions_from_heard(
    planned: list[Word],
    heard: list[Word],
    clip_start: float,
    clip_end: float,
) -> list[Word]:
    """Clock from the clip. Spelling from the corrected transcript.

    Whisper times each word. A token that matches a corrected word keeps that
    spelling. A token that does not, but sits in a gap with the same number of
    unused corrected words, takes those words and keeps the heard clock.
    Words the clip never plays, including a first word cut off at the start, are omitted.
    A long mishearing that swallowed the next corrected words gives those words its span.
    """
    pool = [
        index
        for index, word in enumerate(planned)
        if clip_start - 2.0 <= word.start <= clip_end + 2.0
    ]
    used: set[int] = set()
    assigned: list[tuple[Word, int | None]] = []
    for spoken in heard:
        if spoken.start < clip_start - 0.05 or spoken.start >= clip_end:
            continue
        match = _best_planned(planned, pool, used, spoken)
        if match is not None:
            used.add(match)
        assigned.append((spoken, match))
    _fill_corrected_gaps(planned, used, assigned)

    captions: list[Word] = []
    for spoken, index in assigned:
        if index is None:
            captions.append(
                Word(spoken.text.strip(), spoken.start, spoken.end, _speaker_near(
                    [planned[i] for i in pool], spoken.start
                ))
            )
            continue
        exact = _fold(planned[index].text) == _fold(spoken.text)
        # Only a near-match may own the following corrected words. A gap fill
        # is a different word on the same clock and must not eat them.
        group = [index]
        if not exact and _same(planned[index].text, spoken.text):
            group = [index, *_swallowed_tail(planned, index, used, spoken)]
        for extra in group[1:]:
            used.add(extra)
        span = max(0.04, spoken.end - spoken.start)
        step = span / len(group)
        for offset, planned_index in enumerate(group):
            word = planned[planned_index]
            start = spoken.start + offset * step
            captions.append(Word(word.text, start, start + step, word.speaker))
    return captions


def _fill_corrected_gaps(
    planned: list[Word],
    used: set[int],
    assigned: list[tuple[Word, int | None]],
) -> None:
    """Replace a run of unrecognized heard tokens with the corrected words in that gap.

    The heard start and end stay. Counts must match, and both edges of the gap
    must be the same speaker, so an extra word is not renamed into the next turn.
    """
    cursor = 0
    while cursor < len(assigned):
        if assigned[cursor][1] is not None:
            cursor += 1
            continue
        start = cursor
        while cursor < len(assigned) and assigned[cursor][1] is None:
            cursor += 1
        prev = assigned[start - 1][1] if start else None
        nxt = assigned[cursor][1] if cursor < len(assigned) else None
        if prev is None or nxt is None:
            continue
        if planned[prev].speaker != planned[nxt].speaker:
            continue
        speaker = planned[prev].speaker
        lo = min(planned[prev].start, planned[nxt].start)
        hi = max(planned[prev].start, planned[nxt].start)
        candidates = [
            index
            for index, word in enumerate(planned)
            if index not in used and word.speaker == speaker and lo < word.start < hi
        ]
        if len(candidates) != cursor - start:
            continue
        candidates.sort(key=lambda index: (planned[index].start, index))
        for offset, index in enumerate(candidates):
            spoken = assigned[start + offset][0]
            assigned[start + offset] = (spoken, index)
            used.add(index)


def _best_planned(
    planned: list[Word],
    pool: list[int],
    used: set[int],
    spoken: Word,
) -> int | None:
    """Nearest corrected word that is the same token, not merely the next six in file order.

    Overlapping turns share a timestamp, so file order is not speech order.
    """
    best: int | None = None
    best_key: tuple[int, float] | None = None
    for index in pool:
        if index in used or not _same(planned[index].text, spoken.text):
            continue
        delta = abs(planned[index].start - spoken.start)
        if delta > 12.0:
            continue
        exact = _fold(planned[index].text) == _fold(spoken.text)
        key = (0 if exact else 1, delta)
        if best_key is None or key < best_key:
            best_key = key
            best = index
    return best


def _swallowed_tail(
    planned: list[Word],
    anchor: int,
    used: set[int],
    spoken: Word,
) -> list[int]:
    """Corrected words one misheard token ate, when its span is long enough to say them."""
    room = spoken.end - spoken.start
    speaker = planned[anchor].speaker
    taken: list[int] = []
    for index in range(anchor + 1, len(planned)):
        if index in used or planned[index].speaker != speaker:
            break
        if planned[index].start + 0.05 < planned[anchor].start:
            break
        if planned[index].start - planned[anchor].start > 8.0:
            break
        if room < 0.12 * (len(taken) + 2) or len(taken) >= 4:
            break
        taken.append(index)
    return taken


def _same(left: str, right: str) -> bool:
    a = _fold(left)
    b = _fold(right)
    if not a or not b:
        return False
    if a == b:
        return True
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    return len(short) >= 4 and long.startswith(short)


def _fold(text: str) -> str:
    stripped = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in stripped if not unicodedata.combining(ch) and ch.isalnum())


def _speaker_near(words: list[Word], moment: float) -> str:
    speaker = ""
    for word in words:
        if word.start <= moment + 0.2:
            speaker = word.speaker
        else:
            break
    return speaker
