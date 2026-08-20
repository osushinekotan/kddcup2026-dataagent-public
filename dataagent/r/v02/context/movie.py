from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from dotenv import dotenv_values
from PIL import Image

from .llm_agent import PlainEndpointModelConfig, agentic_completion_sync, image_url_content, text_content
from .sqlite_store import sanitize_identifier

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}
GENERATED_MOVIE_DOC_DIR = Path("doc") / "_generated_video"
MOVIE_FRAME_ARTIFACT_DIR = Path("movie_frames")
MOVIE_CONTEXT_CACHE_DIR_ENV = "DATAAGENT_MOVIE_CONTEXT_CACHE_DIR"
MOVIE_CONTEXT_CACHE_VERSION = "m_v03_movie_context_v1"
MOVIE_CACHE_LOG_ROOT = Path("/logs")

TRANSCRIPTION_PROMPT = """\
Describe this video frame as task-local visual evidence.

Rules:
- Preserve original visible text, language, spelling, numbers, dates, IDs, table headers, and labels exactly when readable.
- Also describe the visual state: what screen, form, chart, table, document, dialog, selection, filter, or action appears.
- Explain relationships visible in the image, such as selected rows, highlighted cells, active controls, headings,
  surrounding labels, units, and whether content appears partial or cut off.
- Use Markdown with these sections: `### Visual state`, `### Visible text`, `### Structured observations`, and
  `### Uncertainty`.
- In `Structured observations`, restate visible tables, key/value pairs, cards, labels, numeric values, file names, IDs,
  and settings in a parser-friendly way.
- If text is cut off or unreadable, mark it as `[unreadable]` instead of guessing.
- Do not infer hidden values, background knowledge, or task conclusions not visible in the image.
- Return only Markdown for this single frame.
"""

MOVIE_SUMMARY_PROMPT = """\
Create a knowledge-style text note from chronological video-frame descriptions.

The output is for a downstream data-analysis agent. Write prose that explains what the video shows over time, including
visible text, entities, labels, tables, values, filters, actions, screen states, and uncertainties that may matter for
answering a later question.

Rules:
- Use only the chronological frame descriptions provided below.
- Preserve original visible labels, source names, field names, units, numbers, dates, IDs, and table values.
- When restating visible table or chart numbers, copy the exact per-frame values and digit grouping. Do not reconcile
  conflicting frames by changing digits, dropping columns, or replacing a table with an inferred total; preserve the
  conflict as uncertainty.
- Preserve short-lived configuration screens, threshold/operator/value panels, selected controls, and boundary examples
  even when a later frame shows a save confirmation, loading screen, or final queue status.
- For binned/range charts, preserve each interval label, count, color/status label, and include/exclude wording. Do not
  infer the final threshold value in the summary unless visible text states it explicitly.
- Keep events and screen states in chronological order.
- Do not include raw frame-by-frame OCR logs, metadata headers, or a table of frames.
- Do not solve the task or infer hidden values.
- Write Markdown prose like a `knowledge.md` note. Short headings and bullets are allowed when they make the note easier
  to use, but avoid rigid schemas and candidate-ranking tables.
"""

_MAX_FRAME_DESCRIPTION_CONTEXT_CHARS = 1_200


@dataclass(frozen=True)
class MovieDocumentSummary:
    source_path: str
    transcript_path: Path
    transcript_source_path: str
    frame_transcript_path: Path
    frame_transcript_source_path: str
    frame_count: int
    raw_candidate_count: int
    skipped_near_duplicate_count: int


@dataclass(frozen=True)
class CachedMovieDocument:
    transcript_path: Path
    frame_transcript_path: Path
    frames_dir: Path
    frame_count: int
    raw_candidate_count: int
    skipped_near_duplicate_count: int


@dataclass(frozen=True)
class MovieModelConfig:
    base_url: str
    api_key: str
    model_name: str


@dataclass(frozen=True)
class ExtractedFrame:
    index: int
    image_path: str
    timestamp_seconds: float
    segment_start_seconds: float
    segment_end_seconds: float
    segment_duration_seconds: float
    sampled_frame_index: int
    diff_from_segment_start: float
    diff_from_previous_output: float | None
    hash_distance_from_previous_output: int | None
    visual_quality_score: float


@dataclass(frozen=True)
class FrameTranscript:
    frame: ExtractedFrame
    transcript: str


@dataclass(frozen=True)
class ExtractionResult:
    source_size: tuple[int, int]
    decoded_size: tuple[int, int]
    source_fps: float | None
    duration_seconds: float | None
    raw_candidate_count: int
    skipped_near_duplicate_count: int
    frames: list[ExtractedFrame]


@dataclass
class Segment:
    start_time: float
    last_time: float
    last_frame_index: int
    start_thumb: np.ndarray
    last_thumb: np.ndarray
    last_frame: bytes
    best_time: float
    best_frame_index: int
    best_thumb: np.ndarray
    best_frame: bytes
    best_quality: float
    max_diff: float
    slot_candidates: list[CandidateFrame]
    next_slot_time: float


@dataclass(frozen=True)
class CandidateFrame:
    timestamp_seconds: float
    segment_start_seconds: float
    segment_end_seconds: float
    segment_duration_seconds: float
    sampled_frame_index: int
    diff_from_segment_start: float
    visual_quality_score: float
    thumb: np.ndarray
    hash_bits: np.ndarray
    frame: bytes


def is_movie_path(relative_path: Path, source_path: Path) -> bool:
    return (
        len(relative_path.parts) >= 2
        and relative_path.parts[0] == "video"
        and source_path.suffix.lower() in VIDEO_SUFFIXES
    )


def parse_movie_documents(
    context_dir: Path,
    video_paths: list[Path],
    *,
    target_task_dir: Path,
    target_context_dir: Path,
) -> list[MovieDocumentSummary]:
    if not video_paths:
        return []

    model_config: MovieModelConfig | None = None
    used_names: set[str] = set()
    summaries: list[MovieDocumentSummary] = []
    for video_path in video_paths:
        source_path = video_path.relative_to(context_dir).as_posix()
        document_name = _unique_document_name(source_path, used_names)
        frames_dir = target_task_dir / MOVIE_FRAME_ARTIFACT_DIR / document_name
        transcript_source_path = (GENERATED_MOVIE_DOC_DIR / f"{document_name}.md").as_posix()
        transcript_path = target_context_dir / transcript_source_path
        frame_transcript_source_path = (GENERATED_MOVIE_DOC_DIR / f"{document_name}.frames.md").as_posix()
        frame_transcript_path = target_context_dir / frame_transcript_source_path
        transcript_path.parent.mkdir(parents=True, exist_ok=True)

        cached_document = _restore_cached_movie_document(
            context_dir=context_dir,
            video_path=video_path,
            document_name=document_name,
            transcript_path=transcript_path,
            frame_transcript_path=frame_transcript_path,
            frames_dir=frames_dir,
        )
        if cached_document is not None:
            summaries.append(
                MovieDocumentSummary(
                    source_path=source_path,
                    transcript_path=transcript_path,
                    transcript_source_path=transcript_source_path,
                    frame_transcript_path=frame_transcript_path,
                    frame_transcript_source_path=frame_transcript_source_path,
                    frame_count=cached_document.frame_count,
                    raw_candidate_count=cached_document.raw_candidate_count,
                    skipped_near_duplicate_count=cached_document.skipped_near_duplicate_count,
                )
            )
            continue

        if model_config is None:
            model_config = _load_movie_model_config()
        extraction = extract_slide_frames(video_path, frames_dir, clean=True)
        _write_movie_transcript(
            frames_dir=frames_dir,
            output_md=transcript_path,
            frame_output_md=frame_transcript_path,
            source_video_path=source_path,
            extraction=extraction,
            model_config=model_config,
        )
        _store_cached_movie_document(
            video_path=video_path,
            transcript_path=transcript_path,
            frame_transcript_path=frame_transcript_path,
            frames_dir=frames_dir,
            extraction=extraction,
        )
        summaries.append(
            MovieDocumentSummary(
                source_path=source_path,
                transcript_path=transcript_path,
                transcript_source_path=transcript_source_path,
                frame_transcript_path=frame_transcript_path,
                frame_transcript_source_path=frame_transcript_source_path,
                frame_count=len(extraction.frames),
                raw_candidate_count=extraction.raw_candidate_count,
                skipped_near_duplicate_count=extraction.skipped_near_duplicate_count,
            )
        )
    return summaries


def _restore_cached_movie_document(
    *,
    context_dir: Path,
    video_path: Path,
    document_name: str,
    transcript_path: Path,
    frame_transcript_path: Path,
    frames_dir: Path,
) -> CachedMovieDocument | None:
    cached_document = _load_movie_context_cache(
        video_path,
        transcript_path=transcript_path,
        frame_transcript_path=frame_transcript_path,
        frames_dir=frames_dir,
    )
    if cached_document is not None:
        return cached_document

    if not _allow_historical_movie_context():
        return None

    historical_document = _load_historical_movie_context(
        context_dir=context_dir,
        video_path=video_path,
        document_name=document_name,
        transcript_path=transcript_path,
        frame_transcript_path=frame_transcript_path,
        frames_dir=frames_dir,
    )
    if historical_document is None:
        return None

    _store_existing_movie_context_cache(
        video_path=video_path,
        transcript_path=transcript_path,
        frame_transcript_path=frame_transcript_path,
        frames_dir=frames_dir,
        cached_document=historical_document,
        origin="historical_run",
    )
    return historical_document


def _load_movie_context_cache(
    video_path: Path,
    *,
    transcript_path: Path,
    frame_transcript_path: Path,
    frames_dir: Path,
) -> CachedMovieDocument | None:
    cache_dir = _movie_context_cache_entry_dir(video_path)
    metadata_path = cache_dir / "metadata.json"
    cached_transcript_path = cache_dir / "transcript.md"
    cached_frame_transcript_path = cache_dir / "frame_transcript.md"
    cached_frames_dir = cache_dir / "frames"
    if (
        not metadata_path.exists()
        or not cached_transcript_path.exists()
        or not cached_frame_transcript_path.exists()
        or not cached_frames_dir.is_dir()
    ):
        return None
    metadata = _read_cache_metadata(metadata_path)
    if metadata is None or metadata.get("cache_version") != MOVIE_CONTEXT_CACHE_VERSION:
        return None
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached_transcript_path, transcript_path)
    frame_transcript_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached_frame_transcript_path, frame_transcript_path)
    _copy_tree(cached_frames_dir, frames_dir)
    return CachedMovieDocument(
        transcript_path=transcript_path,
        frame_transcript_path=frame_transcript_path,
        frames_dir=frames_dir,
        frame_count=_metadata_int(metadata, "frame_count"),
        raw_candidate_count=_metadata_int(metadata, "raw_candidate_count"),
        skipped_near_duplicate_count=_metadata_int(metadata, "skipped_near_duplicate_count"),
    )


def _load_historical_movie_context(
    *,
    context_dir: Path,
    video_path: Path,
    document_name: str,
    transcript_path: Path,
    frame_transcript_path: Path,
    frames_dir: Path,
) -> CachedMovieDocument | None:
    task_id = _task_id_from_context_dir(context_dir)
    if not task_id:
        return None
    log_root = _movie_cache_log_root()
    if not log_root.exists():
        return None

    relative_source = video_path.relative_to(context_dir).as_posix()
    candidates = sorted(
        log_root.glob(f"*/v*/20*/predictions/{task_id}/task/context/{GENERATED_MOVIE_DOC_DIR}/{document_name}.md"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        if candidate.resolve() == transcript_path.resolve():
            continue
        if not _historical_movie_context_matches(candidate, relative_source=relative_source):
            continue
        frame_candidate = candidate.with_name(candidate.name.removesuffix(".md") + ".frames.md")
        if not frame_candidate.is_file():
            continue
        frames_candidate = candidate.parents[3] / MOVIE_FRAME_ARTIFACT_DIR / document_name
        if not frames_candidate.is_dir():
            continue
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, transcript_path)
        frame_transcript_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(frame_candidate, frame_transcript_path)
        _copy_tree(frames_candidate, frames_dir)
        return CachedMovieDocument(
            transcript_path=transcript_path,
            frame_transcript_path=frame_transcript_path,
            frames_dir=frames_dir,
            frame_count=0,
            raw_candidate_count=0,
            skipped_near_duplicate_count=0,
        )
    return None


def _store_cached_movie_document(
    *,
    video_path: Path,
    transcript_path: Path,
    frame_transcript_path: Path,
    frames_dir: Path,
    extraction: ExtractionResult,
) -> None:
    _store_existing_movie_context_cache(
        video_path=video_path,
        transcript_path=transcript_path,
        frame_transcript_path=frame_transcript_path,
        frames_dir=frames_dir,
        cached_document=CachedMovieDocument(
            transcript_path=transcript_path,
            frame_transcript_path=frame_transcript_path,
            frames_dir=frames_dir,
            frame_count=len(extraction.frames),
            raw_candidate_count=extraction.raw_candidate_count,
            skipped_near_duplicate_count=extraction.skipped_near_duplicate_count,
        ),
        origin="generated",
    )


def _store_existing_movie_context_cache(
    *,
    video_path: Path,
    transcript_path: Path,
    frame_transcript_path: Path,
    frames_dir: Path,
    cached_document: CachedMovieDocument,
    origin: str,
) -> None:
    cache_dir = _movie_context_cache_entry_dir(video_path)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(transcript_path, cache_dir / "transcript.md")
        shutil.copy2(frame_transcript_path, cache_dir / "frame_transcript.md")
        _copy_tree(frames_dir, cache_dir / "frames")
        metadata = {
            "cache_version": MOVIE_CONTEXT_CACHE_VERSION,
            "video_sha256": _movie_video_hash(video_path),
            "source_name": video_path.name,
            "origin": origin,
            "frame_count": cached_document.frame_count,
            "raw_candidate_count": cached_document.raw_candidate_count,
            "skipped_near_duplicate_count": cached_document.skipped_near_duplicate_count,
        }
        (cache_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        return


def _copy_tree(source: Path, destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)


def _movie_context_cache_entry_dir(video_path: Path) -> Path:
    return _movie_context_cache_root() / _movie_video_hash(video_path)


def _movie_context_cache_root() -> Path:
    configured = os.environ.get(MOVIE_CONTEXT_CACHE_DIR_ENV)
    if configured:
        return Path(configured)
    return _movie_cache_log_root() / "_movie_context_cache" / "d_v02"


def _movie_cache_log_root() -> Path:
    configured = os.environ.get("DATAAGENT_LOG_ROOT")
    if configured:
        return Path(configured)
    return MOVIE_CACHE_LOG_ROOT


def _allow_historical_movie_context() -> bool:
    value = os.environ.get("DATAAGENT_ALLOW_HISTORICAL_MOVIE_CONTEXT", "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _movie_video_hash(video_path: Path) -> str:
    digest = hashlib.sha256()
    with video_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _task_id_from_context_dir(context_dir: Path) -> str | None:
    task_dir = context_dir.parent
    name = task_dir.name
    return name if name.startswith("task_") else None


def _historical_movie_context_matches(path: Path, *, relative_source: str) -> bool:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return False
    if not text.strip():
        return False
    if f"`{relative_source}`" in text or Path(relative_source).name in text[:2_000]:
        return True
    # NOTE: 古い movie note は最終要約だけを保存しており、source path ヘッダが残らない。
    return True


def _read_cache_metadata(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _metadata_int(metadata: dict[str, Any], key: str) -> int:
    value = metadata.get(key)
    return value if isinstance(value, int) and value >= 0 else 0


def extract_slide_frames(
    video_path: Path,
    output_dir: Path,
    *,
    sample_fps: float = 1.0,
    diff_threshold: float = 0.025,
    dedupe_threshold: float = 0.003,
    similar_hash_threshold: int = 25,
    similar_mad_threshold: float = 0.015,
    similar_edge_iou_threshold: float = 0.45,
    min_segment_seconds: float = 1.0,
    long_segment_sample_seconds: float = 8.0,
    max_long_segment_sample_count: int = 12,
    thumbnail_width: int = 192,
    clean: bool = False,
) -> ExtractionResult:
    if clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reader = imageio_ffmpeg.read_frames(
        str(video_path),
        pix_fmt="rgb24",
        output_params=["-vf", f"fps={sample_fps}"],
    )
    metadata = next(reader)
    width, height = _metadata_size(metadata)

    segment: Segment | None = None
    candidates: list[CandidateFrame] = []
    try:
        for sampled_frame_index, frame in enumerate(reader):
            timestamp = sampled_frame_index / sample_fps
            thumb = _frame_thumbnail(frame, width, height, thumbnail_width)
            if segment is None:
                segment = _new_segment(
                    timestamp,
                    sampled_frame_index,
                    thumb,
                    frame,
                    long_segment_sample_seconds=long_segment_sample_seconds,
                    max_long_segment_sample_count=max_long_segment_sample_count,
                )
                continue

            diff = _mean_absolute_difference(segment.start_thumb, thumb)
            segment_duration = segment.last_time - segment.start_time
            if diff >= diff_threshold and segment_duration >= min_segment_seconds:
                candidates.extend(
                    _candidates_from_segment(segment, long_segment_sample_seconds=long_segment_sample_seconds)
                )
                segment = _new_segment(
                    timestamp,
                    sampled_frame_index,
                    thumb,
                    frame,
                    long_segment_sample_seconds=long_segment_sample_seconds,
                    max_long_segment_sample_count=max_long_segment_sample_count,
                )
                continue
            if diff >= diff_threshold and segment_duration < min_segment_seconds:
                # NOTE: 短すぎる区間は遷移フレームの可能性が高いので保存候補にしない。
                segment = _new_segment(
                    timestamp,
                    sampled_frame_index,
                    thumb,
                    frame,
                    long_segment_sample_seconds=long_segment_sample_seconds,
                    max_long_segment_sample_count=max_long_segment_sample_count,
                )
                continue
            _update_segment(segment, timestamp, sampled_frame_index, thumb, frame, diff)
            _maybe_add_segment_slot_candidate(
                segment,
                timestamp=timestamp,
                sampled_frame_index=sampled_frame_index,
                thumb=thumb,
                frame=frame,
                diff=diff,
                long_segment_sample_seconds=long_segment_sample_seconds,
                max_long_segment_sample_count=max_long_segment_sample_count,
            )
    finally:
        reader.close()

    if segment is not None:
        candidates.extend(_candidates_from_segment(segment, long_segment_sample_seconds=long_segment_sample_seconds))

    merged_candidates, skipped_count = _merge_similar_candidates(
        candidates,
        dedupe_threshold=dedupe_threshold,
        similar_hash_threshold=similar_hash_threshold,
        similar_mad_threshold=similar_mad_threshold,
        similar_edge_iou_threshold=similar_edge_iou_threshold,
    )
    frames = _write_output_frames(output_dir, merged_candidates, width, height)
    return ExtractionResult(
        source_size=tuple(metadata.get("source_size", (width, height))),
        decoded_size=(width, height),
        source_fps=_optional_float(metadata.get("fps")),
        duration_seconds=_optional_float(metadata.get("duration")),
        raw_candidate_count=len(candidates),
        skipped_near_duplicate_count=skipped_count,
        frames=frames,
    )


def _write_movie_transcript(
    *,
    frames_dir: Path,
    output_md: Path,
    frame_output_md: Path,
    source_video_path: str,
    extraction: ExtractionResult,
    model_config: MovieModelConfig,
) -> None:
    header_lines = [
        f"# Movie Context Draft: {source_video_path}",
        "",
        f"- source_video: `{source_video_path}`",
        f"- frame_count: {len(extraction.frames)}",
        f"- duration_seconds: {_format_optional_number(extraction.duration_seconds)}",
        f"- raw_candidate_count: {extraction.raw_candidate_count}",
        f"- skipped_near_duplicate_count: {extraction.skipped_near_duplicate_count}",
        "",
        "This temporary Markdown is written while generating the final movie context note.",
        "",
    ]
    partial_path = output_md.with_suffix(output_md.suffix + ".partial")
    frame_partial_path = frame_output_md.with_suffix(frame_output_md.suffix + ".partial")
    _write_markdown(partial_path, header_lines)
    _write_markdown(frame_partial_path, _raw_frame_header_lines(header_lines))

    frame_transcripts: list[FrameTranscript] = []
    frame_section_lines: list[str] = []
    for frame in extraction.frames:
        frame_path = frames_dir / frame.image_path
        try:
            transcript = _transcribe_frame(model_config=model_config, frame_path=frame_path)
        except Exception as error:
            transcript = _transcription_error_markdown(error)
        frame_transcripts.append(FrameTranscript(frame=frame, transcript=transcript))
        frame_section_lines.extend(_render_frame_section(frame, transcript=transcript))
        _write_markdown(partial_path, [*header_lines, *frame_section_lines])
        _write_markdown(frame_partial_path, [*_raw_frame_header_lines(header_lines), *frame_section_lines])

    try:
        movie_context_note = _summarize_movie_frames(
            model_config=model_config,
            source_video_path=source_video_path,
            frame_transcripts=frame_transcripts,
        )
    except Exception as error:
        movie_context_note = _movie_summary_error_markdown(error)

    final_lines = _render_movie_context_note(movie_context_note)
    _write_markdown(partial_path, final_lines)
    _write_markdown(frame_partial_path, [*_raw_frame_header_lines(header_lines), *frame_section_lines])

    partial_path.replace(output_md)
    frame_partial_path.replace(frame_output_md)


def _raw_frame_header_lines(summary_header_lines: list[str]) -> list[str]:
    return [
        *summary_header_lines,
        "This file preserves per-frame visual descriptions for exact search and evidence recovery.",
        "The summary note may omit details that remain searchable here.",
        "",
    ]


def _transcribe_frame(*, model_config: MovieModelConfig, frame_path: Path) -> str:
    content = [
        text_content(TRANSCRIPTION_PROMPT),
        image_url_content(_image_data_url(frame_path)),
    ]
    try:
        return agentic_completion_sync(
            _plain_model_config(model_config),
            content=content,
            seed=1024,
            max_tokens=2048,
            timeout_seconds=120.0,
        )
    except RuntimeError as error:
        raise RuntimeError(f"failed to transcribe {frame_path.name}: {_short_error_message(error)}") from error


def _summarize_movie_frames(
    *,
    model_config: MovieModelConfig,
    source_video_path: str,
    frame_transcripts: list[FrameTranscript],
) -> str:
    if not frame_transcripts:
        return "(no extracted frames)"

    context = "\n\n".join(_frame_transcript_context(item) for item in frame_transcripts)
    text = (
        f"{MOVIE_SUMMARY_PROMPT}\n\n"
        f"Source video label: `{source_video_path}`\n\n"
        "Chronological frame descriptions:\n\n"
        f"{context}"
    )
    return agentic_completion_sync(
        _plain_model_config(model_config),
        content=text,
        seed=2048,
        max_tokens=4096,
        timeout_seconds=120.0,
    )


def _plain_model_config(model_config: MovieModelConfig) -> PlainEndpointModelConfig:
    return PlainEndpointModelConfig(
        base_url=model_config.base_url,
        api_key=model_config.api_key,
        model_name=model_config.model_name,
    )


def _render_movie_context_note(movie_context_note: str) -> list[str]:
    return [movie_context_note.strip() or "(no movie context note)"]


def _render_frame_section(frame: ExtractedFrame, *, transcript: str) -> list[str]:
    return [
        f"## Frame {frame.index:04d}",
        "",
        f"- frame_image_name: `{frame.image_path}`",
        f"- timestamp_seconds: {frame.timestamp_seconds:g}",
        f"- segment_seconds: {frame.segment_start_seconds:g}-{frame.segment_end_seconds:g}",
        "",
        "### Frame description",
        "",
        transcript.strip() or "(no visible text)",
        "",
    ]


def _write_output_frames(
    output_dir: Path,
    candidates: list[CandidateFrame],
    width: int,
    height: int,
) -> list[ExtractedFrame]:
    frames: list[ExtractedFrame] = []
    previous: CandidateFrame | None = None
    for index, candidate in enumerate(candidates, start=1):
        image_name = f"frame_{index:04d}_t{candidate.timestamp_seconds:07.1f}s.png"
        Image.frombytes("RGB", (width, height), candidate.frame).save(output_dir / image_name)
        previous_diff = None if previous is None else _mean_absolute_difference(previous.thumb, candidate.thumb)
        previous_hash_distance = None if previous is None else _hash_distance(previous.hash_bits, candidate.hash_bits)
        frames.append(
            ExtractedFrame(
                index=index,
                image_path=image_name,
                timestamp_seconds=round(candidate.timestamp_seconds, 3),
                segment_start_seconds=candidate.segment_start_seconds,
                segment_end_seconds=candidate.segment_end_seconds,
                segment_duration_seconds=candidate.segment_duration_seconds,
                sampled_frame_index=candidate.sampled_frame_index,
                diff_from_segment_start=candidate.diff_from_segment_start,
                diff_from_previous_output=None if previous_diff is None else round(previous_diff, 6),
                hash_distance_from_previous_output=previous_hash_distance,
                visual_quality_score=candidate.visual_quality_score,
            )
        )
        previous = candidate
    return frames


def _frame_transcript_context(item: FrameTranscript) -> str:
    transcript = _truncate_text(item.transcript.strip(), limit=_MAX_FRAME_DESCRIPTION_CONTEXT_CHARS)
    return f"{_frame_image_label(item.frame)}\nFrame description:\n{transcript}"


def _frame_image_label(frame: ExtractedFrame) -> str:
    return (
        f"Frame {frame.index:04d}: image={frame.image_path}, timestamp={frame.timestamp_seconds:g}s, "
        f"segment={frame.segment_start_seconds:g}-{frame.segment_end_seconds:g}s"
    )


def _new_segment(
    timestamp: float,
    sampled_frame_index: int,
    thumb: np.ndarray,
    frame: bytes,
    *,
    long_segment_sample_seconds: float,
    max_long_segment_sample_count: int,
) -> Segment:
    quality = _frame_quality(thumb)
    slot_candidates = []
    if max_long_segment_sample_count > 0 and long_segment_sample_seconds > 0:
        slot_candidates.append(
            _candidate_from_frame(
                timestamp=timestamp,
                sampled_frame_index=sampled_frame_index,
                thumb=thumb,
                frame=frame,
                segment_start_time=timestamp,
                segment_end_time=timestamp,
                diff_from_segment_start=0.0,
                visual_quality_score=quality,
            )
        )
    return Segment(
        start_time=timestamp,
        last_time=timestamp,
        last_frame_index=sampled_frame_index,
        start_thumb=thumb,
        last_thumb=thumb,
        last_frame=frame,
        best_time=timestamp,
        best_frame_index=sampled_frame_index,
        best_thumb=thumb,
        best_frame=frame,
        best_quality=quality,
        max_diff=0.0,
        slot_candidates=slot_candidates,
        next_slot_time=timestamp + long_segment_sample_seconds,
    )


def _update_segment(
    segment: Segment,
    timestamp: float,
    sampled_frame_index: int,
    thumb: np.ndarray,
    frame: bytes,
    diff: float,
) -> None:
    segment.last_time = timestamp
    segment.last_frame_index = sampled_frame_index
    segment.last_thumb = thumb
    segment.last_frame = frame
    segment.max_diff = max(segment.max_diff, diff)
    quality = _frame_quality(thumb)
    if quality > segment.best_quality:
        # NOTE: 区間末尾が暗転や遷移画面になる動画では、最後のフレームより読みやすいフレームを代表にする。
        segment.best_time = timestamp
        segment.best_frame_index = sampled_frame_index
        segment.best_thumb = thumb
        segment.best_frame = frame
        segment.best_quality = quality


def _maybe_add_segment_slot_candidate(
    segment: Segment,
    *,
    timestamp: float,
    sampled_frame_index: int,
    thumb: np.ndarray,
    frame: bytes,
    diff: float,
    long_segment_sample_seconds: float,
    max_long_segment_sample_count: int,
) -> None:
    if long_segment_sample_seconds <= 0 or max_long_segment_sample_count <= 0:
        return
    if len(segment.slot_candidates) >= max_long_segment_sample_count:
        return
    if timestamp + 1e-9 < segment.next_slot_time:
        return
    segment.slot_candidates.append(
        _candidate_from_frame(
            timestamp=timestamp,
            sampled_frame_index=sampled_frame_index,
            thumb=thumb,
            frame=frame,
            segment_start_time=segment.start_time,
            segment_end_time=timestamp,
            diff_from_segment_start=diff,
        )
    )
    while segment.next_slot_time <= timestamp + 1e-9:
        segment.next_slot_time += long_segment_sample_seconds


def _candidates_from_segment(segment: Segment, *, long_segment_sample_seconds: float) -> list[CandidateFrame]:
    representative = _candidate_from_segment(segment)
    if segment.last_time - segment.start_time < long_segment_sample_seconds:
        return [representative]
    return [*segment.slot_candidates, representative]


def _candidate_from_segment(segment: Segment) -> CandidateFrame:
    last_quality = _frame_quality(segment.last_thumb)
    use_best_frame = segment.best_quality > last_quality * 1.25
    timestamp = segment.best_time if use_best_frame else segment.last_time
    frame_index = segment.best_frame_index if use_best_frame else segment.last_frame_index
    thumb = segment.best_thumb if use_best_frame else segment.last_thumb
    frame = segment.best_frame if use_best_frame else segment.last_frame
    quality = segment.best_quality if use_best_frame else last_quality
    return _candidate_from_frame(
        timestamp=timestamp,
        sampled_frame_index=frame_index,
        thumb=thumb,
        frame=frame,
        segment_start_time=segment.start_time,
        segment_end_time=segment.last_time,
        diff_from_segment_start=segment.max_diff,
        visual_quality_score=quality,
    )


def _candidate_from_frame(
    *,
    timestamp: float,
    sampled_frame_index: int,
    thumb: np.ndarray,
    frame: bytes,
    segment_start_time: float,
    segment_end_time: float,
    diff_from_segment_start: float,
    visual_quality_score: float | None = None,
) -> CandidateFrame:
    quality = _frame_quality(thumb) if visual_quality_score is None else visual_quality_score
    return CandidateFrame(
        timestamp_seconds=timestamp,
        segment_start_seconds=round(segment_start_time, 3),
        segment_end_seconds=round(segment_end_time, 3),
        segment_duration_seconds=round(max(0.0, segment_end_time - segment_start_time), 3),
        sampled_frame_index=sampled_frame_index,
        diff_from_segment_start=round(diff_from_segment_start, 6),
        visual_quality_score=round(quality, 6),
        thumb=thumb,
        hash_bits=_difference_hash(thumb),
        frame=frame,
    )


def _merge_similar_candidates(
    candidates: list[CandidateFrame],
    *,
    dedupe_threshold: float,
    similar_hash_threshold: int,
    similar_mad_threshold: float,
    similar_edge_iou_threshold: float,
) -> tuple[list[CandidateFrame], int]:
    merged: list[CandidateFrame] = []
    skipped_count = 0
    for candidate in candidates:
        if not merged:
            merged.append(candidate)
            continue
        previous = merged[-1]
        diff = _mean_absolute_difference(previous.thumb, candidate.thumb)
        hash_distance = _hash_distance(previous.hash_bits, candidate.hash_bits)
        edge_iou = _edge_iou(previous.thumb, candidate.thumb)
        is_similar_low_motion_frame = diff <= similar_mad_threshold and (
            hash_distance <= similar_hash_threshold or edge_iou >= similar_edge_iou_threshold
        )
        if diff <= dedupe_threshold or is_similar_low_motion_frame:
            skipped_count += 1
            if candidate.visual_quality_score >= previous.visual_quality_score * 0.9:
                merged[-1] = candidate
            continue
        merged.append(candidate)
    return merged, skipped_count


def _frame_thumbnail(frame: bytes, width: int, height: int, thumbnail_width: int) -> np.ndarray:
    image = Image.frombytes("RGB", (width, height), frame)
    thumbnail_height = max(1, round(height * thumbnail_width / width))
    thumbnail = image.convert("L").resize((thumbnail_width, thumbnail_height), Image.Resampling.BILINEAR)
    return np.asarray(thumbnail, dtype=np.float32) / 255.0


def _frame_quality(thumb: np.ndarray) -> float:
    contrast = float(np.std(thumb))
    foreground = float(np.mean((thumb < 0.92) & (thumb > 0.08)))
    vertical_edges = float(np.mean(np.abs(np.diff(thumb, axis=0))))
    horizontal_edges = float(np.mean(np.abs(np.diff(thumb, axis=1))))
    return contrast + (0.12 * foreground) + (0.08 * (vertical_edges + horizontal_edges))


def _difference_hash(thumb: np.ndarray, hash_width: int = 16, hash_height: int = 16) -> np.ndarray:
    image = Image.fromarray(np.uint8(np.clip(thumb, 0.0, 1.0) * 255), mode="L").resize(
        (hash_width + 1, hash_height),
        Image.Resampling.BILINEAR,
    )
    values = np.asarray(image, dtype=np.uint8)
    return values[:, 1:] > values[:, :-1]


def _edge_iou(left: np.ndarray, right: np.ndarray) -> float:
    left_edges = _edge_mask(left)
    right_edges = _edge_mask(right)
    union = int(np.count_nonzero(left_edges | right_edges))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(left_edges & right_edges) / union)


def _edge_mask(thumb: np.ndarray) -> np.ndarray:
    vertical = np.zeros_like(thumb, dtype=np.float32)
    horizontal = np.zeros_like(thumb, dtype=np.float32)
    vertical[1:, :] = np.abs(np.diff(thumb, axis=0))
    horizontal[:, 1:] = np.abs(np.diff(thumb, axis=1))
    return np.maximum(vertical, horizontal) > 0.08


def _mean_absolute_difference(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        raise ValueError(f"thumbnail shape mismatch: {left.shape} != {right.shape}")
    return float(np.mean(np.abs(left - right)))


def _hash_distance(left: np.ndarray, right: np.ndarray) -> int:
    if left.shape != right.shape:
        raise ValueError(f"hash shape mismatch: {left.shape} != {right.shape}")
    return int(np.count_nonzero(left != right))


def _metadata_size(metadata: dict[str, Any]) -> tuple[int, int]:
    size = metadata.get("size")
    if (
        isinstance(size, tuple)
        and len(size) == 2
        and isinstance(size[0], int)
        and isinstance(size[1], int)
        and size[0] > 0
        and size[1] > 0
    ):
        return size
    raise ValueError(f"could not determine decoded video size from metadata: {metadata!r}")


def _load_movie_model_config() -> MovieModelConfig:
    env_file = dotenv_values(Path.cwd() / ".env")
    base_url = _config_value(env_file, "MODEL_API_URL")
    api_key = _config_value(env_file, "MODEL_API_KEY")
    model_name = _config_value(env_file, "MODEL_NAME")
    missing = [
        name
        for name, value in (
            ("MODEL_API_URL", base_url),
            ("MODEL_API_KEY", api_key),
            ("MODEL_NAME", model_name),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(f"movie transcription is missing model environment variables: {', '.join(missing)}")
    return MovieModelConfig(base_url=base_url, api_key=api_key, model_name=model_name)


def _config_value(env_file: dict[str, str | None], name: str) -> str:
    return (env_file.get(name) or os.environ.get(name) or "").strip()


def _image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _transcription_error_markdown(error: Exception) -> str:
    return f"**Transcription error:** `{type(error).__name__}: {_short_error_message(error)}`"


def _movie_summary_error_markdown(error: Exception) -> str:
    return f"**Movie context note error:** `{type(error).__name__}: {_short_error_message(error)}`"


def _short_error_message(error: Exception | None) -> str:
    if error is None:
        return "unknown error"
    return str(error).splitlines()[0] if str(error).strip() else type(error).__name__


def _format_optional_number(value: float | None) -> str:
    return "unknown" if value is None else f"{value:g}"


def _optional_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _unique_document_name(source_path: str, used_names: set[str]) -> str:
    base_name = sanitize_identifier(Path(source_path).with_suffix("").as_posix())
    candidate = base_name
    suffix = 2
    while candidate in used_names:
        candidate = f"{base_name}_{suffix}"
        suffix += 1
    used_names.add(candidate)
    return candidate


def _write_markdown(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _truncate_text(text: str, *, limit: int) -> str:
    compact = text.strip()
    if len(compact) <= limit:
        return compact
    edge = limit // 2
    return compact[:edge].rstrip() + "\n...[truncated transcript excerpt]...\n" + compact[-edge:].lstrip()
