from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from liteparse import LiteParse
from PIL import Image

from .llm_agent import agentic_completion_sync, image_url_content, text_content
from .movie import (
    MOVIE_CACHE_LOG_ROOT,
    MovieModelConfig,
    _image_data_url,
    _load_movie_model_config,
    _plain_model_config,
    _short_error_message,
    _unique_document_name,
    _write_markdown,
)

GENERATED_PDF_DOC_DIR = Path("doc") / "_generated_pdf"
PDF_PAGE_ARTIFACT_DIR = Path("pdf_pages")
PDF_CONTEXT_CACHE_DIR_ENV = "DATAAGENT_PDF_CONTEXT_CACHE_DIR"
PDF_CONTEXT_CACHE_VERSION = "f_v02_liteparse_record_context_v1"
PDF_CONTEXT_MODE_ENV = "DATAAGENT_PDF_CONTEXT_MODE"
PDF_VISION_MAX_PAGES_ENV = "DATAAGENT_PDF_VISION_MAX_PAGES"
PDF_LLM_MAX_WORKERS_ENV = "DATAAGENT_PDF_LLM_MAX_WORKERS"
PDF_VISION_DEFAULT_MAX_PAGES = 64
PDF_LLM_DEFAULT_MAX_WORKERS = 4
PDF_RENDER_DPI = 180
PDF_IMAGE_MAX_SIDE = 1800
PDF_RENDER_TIMEOUT_SECONDS_PER_PAGE = 20
PDF_TEXT_MIN_TOTAL_CHARS = 500
PDF_LITEPARSE_WORKERS = 4
PDF_SOURCE_PAGE_MARKER_TEMPLATE = "<!-- source_page: {page_number} -->"

PDF_PAGE_TRANSCRIPTION_PROMPT = """\
Transcribe this PDF page image into source-faithful Markdown for downstream data analysis.

Rules:
- Preserve visible text, spelling, source-language labels, numbers, signs, dates, IDs, units, and footnotes exactly when readable.
- Preserve the page's reading order, headings, paragraph boundaries, bullets, and obvious line groups.
- Use Markdown pipe tables only when the PDF page visibly contains a clear table with readable headers and row boundaries.
- Do not convert prose, key/value blocks, or ambiguous column-like text into synthetic tables.
- Do not merge fields across distant lines or pages, and do not create record ids, join keys, or normalized schemas.
- Preserve blank, zero, missing, not applicable, and unavailable values as distinct when the page makes that distinction visible.
- Mark unreadable text as `[unreadable]` instead of guessing.
- Do not solve the user task, rank rows, calculate derived values, or infer hidden values.
- Return only Markdown for this single PDF page.
"""


@dataclass(frozen=True)
class PdfDocumentSummary:
    source_path: str
    markdown_path: Path
    markdown_source_path: str
    page_count: int
    rendered_page_count: int


@dataclass(frozen=True)
class PdfPageText:
    page_number: int
    text: str


@dataclass(frozen=True)
class CachedPdfDocument:
    markdown_path: Path
    page_count: int
    processed_page_count: int
    rendered_page_count: int


@dataclass(frozen=True)
class RenderedPdfPages:
    page_count: int
    page_paths: list[Path]


def parse_pdf_documents(
    context_dir: Path,
    pdf_paths: list[Path],
    *,
    target_task_dir: Path,
    target_context_dir: Path,
) -> list[PdfDocumentSummary]:
    if not pdf_paths:
        return []

    model_config: MovieModelConfig | None = None
    used_names: set[str] = set()
    summaries: list[PdfDocumentSummary] = []
    for pdf_path in pdf_paths:
        source_path = pdf_path.relative_to(context_dir).as_posix()
        document_name = _unique_document_name(source_path, used_names)
        markdown_source_path = (GENERATED_PDF_DOC_DIR / f"{document_name}.md").as_posix()
        markdown_path = target_context_dir / markdown_source_path
        pages_dir = target_task_dir / PDF_PAGE_ARTIFACT_DIR / document_name

        cached_document = _restore_cached_pdf_document(
            context_dir=context_dir,
            pdf_path=pdf_path,
            document_name=document_name,
            markdown_path=markdown_path,
        )
        if cached_document is not None:
            summaries.append(
                PdfDocumentSummary(
                    source_path=source_path,
                    markdown_path=markdown_path,
                    markdown_source_path=markdown_source_path,
                    page_count=cached_document.page_count,
                    rendered_page_count=cached_document.rendered_page_count,
                )
            )
            continue

        strategy = _pdf_context_mode()
        try:
            page_count, rendered_page_count = _write_pdf_markdown(
                pdf_path=pdf_path,
                source_path=source_path,
                output_md=markdown_path,
                pages_dir=pages_dir,
                model_config=model_config,
                strategy=strategy,
            )
        except Exception:
            continue

        _store_cached_pdf_document(
            pdf_path=pdf_path,
            markdown_path=markdown_path,
            page_count=page_count,
            processed_page_count=_processed_page_count(markdown_path),
            rendered_page_count=rendered_page_count,
            strategy=strategy,
        )
        summaries.append(
            PdfDocumentSummary(
                source_path=source_path,
                markdown_path=markdown_path,
                markdown_source_path=markdown_source_path,
                page_count=page_count,
                rendered_page_count=rendered_page_count,
            )
        )
    return summaries


def _restore_cached_pdf_document(
    *,
    context_dir: Path,
    pdf_path: Path,
    document_name: str,
    markdown_path: Path,
) -> CachedPdfDocument | None:
    cached_document = _load_pdf_context_cache(pdf_path, markdown_path=markdown_path)
    if cached_document is not None:
        return cached_document

    historical_document = _load_historical_pdf_context(
        context_dir=context_dir,
        pdf_path=pdf_path,
        document_name=document_name,
        markdown_path=markdown_path,
    )
    if historical_document is None:
        return None

    _store_existing_pdf_context_cache(
        pdf_path=pdf_path,
        markdown_path=markdown_path,
        cached_document=historical_document,
        origin="historical_run",
        strategy="historical",
    )
    return historical_document


def extract_pdf_page_texts(pdf_path: Path) -> tuple[int, list[PdfPageText]]:
    parser = LiteParse(output_format="markdown", ocr_enabled=False, quiet=True, num_workers=PDF_LITEPARSE_WORKERS)
    result = parser.parse(pdf_path)
    page_texts = [
        PdfPageText(
            page_number=int(page.page_num),
            text=_clean_liteparse_page_text(str(page.text or "")),
        )
        for page in result.pages
    ]
    return len(result.pages), page_texts


def _clean_liteparse_page_text(text: str) -> str:
    lines: list[str] = []
    previous_was_blank = False
    for raw_line in text.replace("\x00", " ").replace("\xa0", " ").splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            if lines and not previous_was_blank:
                lines.append("")
            previous_was_blank = True
            continue
        if lines and not previous_was_blank and _ends_sentence(lines[-1]) and not _starts_continuation(line):
            lines.append("")
        lines.append(line)
        previous_was_blank = False
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _ends_sentence(line: str) -> bool:
    return line.rstrip().endswith((".", "!", "?", ";", "。", "！", "？", "；"))


def _starts_continuation(line: str) -> bool:
    stripped = line.lstrip()
    if not stripped:
        return True
    first = stripped[0]
    return first in ",.;:!?，。；：！？)]}）】、" or first.islower()


def _load_pdf_context_cache(pdf_path: Path, *, markdown_path: Path) -> CachedPdfDocument | None:
    cache_dir = _pdf_context_cache_entry_dir(pdf_path)
    metadata_path = cache_dir / "metadata.json"
    cached_markdown_path = cache_dir / "document.md"
    if not metadata_path.exists() or not cached_markdown_path.exists():
        return None
    metadata = _read_cache_metadata(metadata_path)
    if metadata is None or metadata.get("cache_version") != PDF_CONTEXT_CACHE_VERSION:
        return None
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached_markdown_path, markdown_path)
    return CachedPdfDocument(
        markdown_path=markdown_path,
        page_count=_metadata_int(metadata, "page_count"),
        processed_page_count=_metadata_int(metadata, "processed_page_count"),
        rendered_page_count=_metadata_int(metadata, "rendered_page_count"),
    )


def _load_historical_pdf_context(
    *,
    context_dir: Path,
    pdf_path: Path,
    document_name: str,
    markdown_path: Path,
) -> CachedPdfDocument | None:
    task_id = _task_id_from_context_dir(context_dir)
    if not task_id:
        return None
    log_root = _pdf_cache_log_root()
    if not log_root.exists():
        return None

    relative_source = pdf_path.relative_to(context_dir).as_posix()
    candidates = sorted(
        log_root.glob(f"*/v*/20*/predictions/{task_id}/task/context/{GENERATED_PDF_DOC_DIR}/{document_name}.md"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        if candidate.resolve() == markdown_path.resolve():
            continue
        if not _historical_pdf_context_matches(candidate, relative_source=relative_source):
            continue
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, markdown_path)
        return CachedPdfDocument(
            markdown_path=markdown_path,
            page_count=_metadata_int_from_markdown(candidate, "page_count"),
            processed_page_count=_processed_page_count(candidate),
            rendered_page_count=_metadata_int_from_markdown(candidate, "rendered_page_count"),
        )
    return None


def _store_cached_pdf_document(
    *,
    pdf_path: Path,
    markdown_path: Path,
    page_count: int,
    processed_page_count: int,
    rendered_page_count: int,
    strategy: str,
) -> None:
    _store_existing_pdf_context_cache(
        pdf_path=pdf_path,
        markdown_path=markdown_path,
        cached_document=CachedPdfDocument(
            markdown_path=markdown_path,
            page_count=page_count,
            processed_page_count=processed_page_count,
            rendered_page_count=rendered_page_count,
        ),
        origin="generated",
        strategy=strategy,
    )


def _store_existing_pdf_context_cache(
    *,
    pdf_path: Path,
    markdown_path: Path,
    cached_document: CachedPdfDocument,
    origin: str,
    strategy: str,
) -> None:
    cache_dir = _pdf_context_cache_entry_dir(pdf_path)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(markdown_path, cache_dir / "document.md")
        metadata = {
            "cache_version": PDF_CONTEXT_CACHE_VERSION,
            "pdf_sha256": _pdf_file_hash(pdf_path),
            "source_name": pdf_path.name,
            "origin": origin,
            "strategy": strategy,
            "page_count": cached_document.page_count,
            "processed_page_count": cached_document.processed_page_count,
            "rendered_page_count": cached_document.rendered_page_count,
        }
        (cache_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        return


def render_pdf_pages(pdf_path: Path, output_dir: Path) -> RenderedPdfPages:
    max_pages = _max_pages()
    page_count = _pdf_page_count(pdf_path)
    page_limit = min(page_count, max_pages)
    if page_limit <= 0:
        return RenderedPdfPages(page_count=page_count, page_paths=[])

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = output_dir / "page"
    command = [
        "pdftoppm",
        "-png",
        "-r",
        str(PDF_RENDER_DPI),
        "-f",
        "1",
        "-l",
        str(page_limit),
        str(pdf_path),
        str(prefix),
    ]
    subprocess.run(
        command,
        check=True,
        capture_output=True,
        timeout=max(60, page_limit * PDF_RENDER_TIMEOUT_SECONDS_PER_PAGE),
    )
    page_paths = sorted(output_dir.glob("page-*.png"), key=_rendered_page_sort_key)
    for page_path in page_paths:
        _resize_page_image(page_path)
    return RenderedPdfPages(page_count=page_count, page_paths=page_paths)


def _write_pdf_markdown(
    *,
    pdf_path: Path,
    source_path: str,
    output_md: Path,
    pages_dir: Path,
    model_config: MovieModelConfig | None,
    strategy: str,
) -> tuple[int, int]:
    page_count, page_texts = extract_pdf_page_texts(pdf_path)
    if _should_use_text_cleanup(strategy, page_texts):
        _write_pdf_text_markdown(
            pdf_path=pdf_path,
            source_path=source_path,
            output_md=output_md,
            page_count=page_count,
            page_texts=page_texts,
        )
        return page_count, 0

    if model_config is None:
        model_config = _load_movie_model_config()
    rendered = render_pdf_pages(pdf_path, pages_dir)
    if not rendered.page_paths:
        raise RuntimeError(f"no rendered PDF pages: {source_path}")
    _write_pdf_image_markdown(
        pdf_path=pdf_path,
        source_path=source_path,
        output_md=output_md,
        rendered=rendered,
        model_config=model_config,
    )
    return rendered.page_count, len(rendered.page_paths)


def _write_pdf_text_markdown(
    *,
    pdf_path: Path,
    source_path: str,
    output_md: Path,
    page_count: int,
    page_texts: list[PdfPageText],
) -> None:
    if not page_texts:
        raise RuntimeError(f"no extracted PDF text pages: {source_path}")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_md.with_suffix(output_md.suffix + ".partial")
    header_lines = _header_lines(
        source_path=source_path,
        source_filename=pdf_path.name,
        page_count=page_count,
        processed_page_count=len(page_texts),
        strategy="liteparse_record_cleanup",
    )
    _write_markdown(partial_path, header_lines)

    page_markdown_by_number: dict[int, str] = {}
    for page in page_texts:
        page_markdown_by_number[page.page_number] = page.text
        _write_markdown(
            partial_path,
            [
                *header_lines,
                *_render_completed_page_sections(page_markdown_by_number),
            ],
        )

    metadata_lines = _metadata_lines(
        source_path=source_path,
        page_count=page_count,
        processed_page_count=len(page_texts),
        strategy="liteparse_record_cleanup",
    )
    _write_markdown(
        partial_path,
        [
            *header_lines,
            *_render_completed_page_sections(page_markdown_by_number),
            *metadata_lines,
        ],
    )
    partial_path.replace(output_md)


def _write_pdf_image_markdown(
    *,
    pdf_path: Path,
    source_path: str,
    output_md: Path,
    rendered: RenderedPdfPages,
    model_config: MovieModelConfig,
) -> None:
    output_md.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_md.with_suffix(output_md.suffix + ".partial")
    header_lines = _header_lines(
        source_path=source_path,
        source_filename=pdf_path.name,
        page_count=rendered.page_count,
        processed_page_count=len(rendered.page_paths),
        strategy="page_image_vision",
    )
    _write_markdown(partial_path, header_lines)

    page_markdown_by_number: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=_llm_max_workers()) as executor:
        futures = {
            executor.submit(
                _transcribe_pdf_page_image,
                model_config=model_config,
                page_path=page_path,
                source_path=source_path,
                page_number=index,
            ): index
            for index, page_path in enumerate(rendered.page_paths, start=1)
        }
        for future in as_completed(futures):
            page_number = futures[future]
            try:
                page_markdown_by_number[page_number] = future.result()
            except Exception as error:
                page_markdown_by_number[page_number] = _page_error_markdown(error)
            _write_markdown(
                partial_path,
                [
                    *header_lines,
                    *_render_completed_page_sections(page_markdown_by_number),
                ],
            )

    metadata_lines = _metadata_lines(
        source_path=source_path,
        page_count=rendered.page_count,
        processed_page_count=len(rendered.page_paths),
        strategy="page_image_vision",
    )
    _write_markdown(
        partial_path,
        [
            *header_lines,
            *_render_completed_page_sections(page_markdown_by_number),
            *metadata_lines,
        ],
    )
    partial_path.replace(output_md)


def _transcribe_pdf_page_image(
    *,
    model_config: MovieModelConfig,
    page_path: Path,
    source_path: str,
    page_number: int,
) -> str:
    text = f"{PDF_PAGE_TRANSCRIPTION_PROMPT}\n\nSource PDF label: `{source_path}`\nPage number: {page_number}\n"
    content = [
        text_content(text),
        image_url_content(_image_data_url(page_path)),
    ]
    try:
        return agentic_completion_sync(
            _plain_model_config(model_config),
            content=content,
            seed=4096 + page_number,
            max_tokens=4096,
            timeout_seconds=180.0,
        )
    except RuntimeError as error:
        raise RuntimeError(f"failed to transcribe PDF page {page_number}: {_short_error_message(error)}") from error


def _header_lines(
    *,
    source_path: str,
    source_filename: str,
    page_count: int,
    processed_page_count: int,
    strategy: str,
) -> list[str]:
    return [
        f"# PDF Context Draft: {source_path}",
        "",
        f"- source_pdf: `{source_path}`",
        f"- page_count: {page_count}",
        f"- processed_page_count: {processed_page_count}",
        f"- pdf_context_strategy: `{strategy}`",
        f"- source_filename: `{source_filename}`",
        "",
    ]


def _render_completed_page_sections(page_markdown_by_number: dict[int, str]) -> list[str]:
    lines: list[str] = []
    for page_number in sorted(page_markdown_by_number):
        lines.extend(_render_page_section(page_number, page_markdown=page_markdown_by_number[page_number]))
    return lines


def _render_page_section(page_number: int, *, page_markdown: str) -> list[str]:
    return [
        PDF_SOURCE_PAGE_MARKER_TEMPLATE.format(page_number=page_number),
        page_markdown.strip() or "(no visible text)",
        "",
    ]


def _page_error_markdown(error: Exception) -> str:
    return f"**PDF page transcription error:** `{type(error).__name__}: {_short_error_message(error)}`"


def _metadata_lines(
    *,
    source_path: str,
    page_count: int,
    processed_page_count: int,
    strategy: str,
) -> list[str]:
    return [
        "",
        "## PDF context metadata",
        "",
        "```json",
        json.dumps(
            {
                "source_pdf": source_path,
                "page_count": page_count,
                "processed_page_count": processed_page_count,
                "strategy": strategy,
            },
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
    ]


def _should_use_text_cleanup(strategy: str, page_texts: list[PdfPageText]) -> bool:
    if strategy == "text":
        return True
    if strategy == "vision":
        return False
    total_chars = sum(len(page.text) for page in page_texts)
    return total_chars >= PDF_TEXT_MIN_TOTAL_CHARS


def _pdf_context_mode() -> str:
    mode = os.environ.get(PDF_CONTEXT_MODE_ENV, "text").strip().lower()
    return mode if mode in {"auto", "text", "vision"} else "text"


def _llm_max_workers() -> int:
    raw_value = os.environ.get(PDF_LLM_MAX_WORKERS_ENV, "").strip()
    if not raw_value:
        return PDF_LLM_DEFAULT_MAX_WORKERS
    try:
        return max(1, int(raw_value))
    except ValueError:
        return PDF_LLM_DEFAULT_MAX_WORKERS


def _max_pages() -> int:
    raw_value = os.environ.get(PDF_VISION_MAX_PAGES_ENV, "").strip()
    if not raw_value:
        return PDF_VISION_DEFAULT_MAX_PAGES
    try:
        return max(1, int(raw_value))
    except ValueError:
        return PDF_VISION_DEFAULT_MAX_PAGES


def _pdf_page_count(pdf_path: Path) -> int:
    result = subprocess.run(
        ["pdfinfo", str(pdf_path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    for line in result.stdout.splitlines():
        match = re.match(r"^Pages:\s*(\d+)\s*$", line)
        if match is not None:
            return int(match.group(1))
    raise RuntimeError(f"failed to read PDF page count: {pdf_path}")


def _rendered_page_sort_key(path: Path) -> tuple[int, str]:
    stem = path.stem
    suffix = stem.rsplit("-", 1)[-1]
    try:
        return (int(suffix), path.name)
    except ValueError:
        return (0, path.name)


def _resize_page_image(path: Path) -> None:
    with Image.open(path) as image:
        width, height = image.size
        max_side = max(width, height)
        if max_side <= PDF_IMAGE_MAX_SIDE:
            return
        scale = PDF_IMAGE_MAX_SIDE / max_side
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        resized = image.resize(new_size, Image.Resampling.LANCZOS)
        resized.save(path)


def _pdf_context_cache_entry_dir(pdf_path: Path) -> Path:
    return _pdf_context_cache_root() / _pdf_file_hash(pdf_path)


def _pdf_context_cache_root() -> Path:
    configured = os.environ.get(PDF_CONTEXT_CACHE_DIR_ENV)
    if configured:
        return Path(configured)
    return _pdf_cache_log_root() / "_pdf_context_cache" / "f_v02"


def _pdf_cache_log_root() -> Path:
    configured = os.environ.get("DATAAGENT_LOG_ROOT")
    if configured:
        return Path(configured)
    return MOVIE_CACHE_LOG_ROOT


def _pdf_file_hash(pdf_path: Path) -> str:
    digest = hashlib.sha256()
    with pdf_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _task_id_from_context_dir(context_dir: Path) -> str | None:
    task_dir = context_dir.parent
    name = task_dir.name
    return name if name.startswith("task_") else None


def _historical_pdf_context_matches(path: Path, *, relative_source: str) -> bool:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return False
    if not text.strip():
        return False
    if "## Cross-page record index" in text:
        return False
    if "<!-- source_page:" not in text:
        return False
    return f"`{relative_source}`" in text or Path(relative_source).name in text[:2_000]


def _read_cache_metadata(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _metadata_int(metadata: dict[str, Any], key: str) -> int:
    value = metadata.get(key)
    return value if isinstance(value, int) and value >= 0 else 0


def _metadata_int_from_markdown(path: Path, key: str) -> int:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0
    prefix = f"- {key}: "
    for line in lines[:40]:
        if not line.startswith(prefix):
            continue
        try:
            return max(0, int(line.removeprefix(prefix).strip()))
        except ValueError:
            return 0
    return 0


def _processed_page_count(path: Path) -> int:
    try:
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("<!-- source_page:"))
    except OSError:
        return 0
