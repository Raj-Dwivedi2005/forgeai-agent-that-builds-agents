"""Document ingestion and chunking for PDF, TXT, MD, CSV, and DOCX files."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from forgeai.schemas import DocumentChunk, IngestionFileStatus, IngestionReport

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".docx"}


def _read_text_with_fallback(path: Path) -> str:
    raw = path.read_bytes()
    if not raw:
        return ""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {idx}]\n{text.strip()}")
        return "\n\n".join(pages)
    except Exception:
        # Fallback: extract plain ASCII strings if PDF is damaged
        raw = path.read_bytes()
        matches = re.findall(rb"\(([^()]{3,})\)", raw)
        decoded = [m.decode("latin-1", errors="ignore") for m in matches]
        return "\n".join(decoded)


def _extract_docx_text(path: Path) -> str:
    try:
        import docx  # type: ignore[import-untyped]

        document = docx.Document(str(path))
        parts: list[str] = []
        for para in document.paragraphs:
            if para.text.strip():
                parts.append(para.text.strip())
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        return "\n".join(parts)
    except Exception:
        # Pure-stdlib XML fallback
        with zipfile.ZipFile(path, "r") as zf:
            if "word/document.xml" not in zf.namelist():
                return ""
            xml_bytes = zf.read("word/document.xml")
        root = ElementTree.fromstring(xml_bytes)
        texts = [elem.text.strip() for elem in root.iter() if elem.tag.endswith("}t") and elem.text]
        return " ".join(texts)


def _extract_csv_records(path: Path) -> tuple[list[str], list[str]]:
    """Return (headers, formatted_row_lines) for a CSV file."""
    content = _read_text_with_fallback(path)
    if not content.strip():
        return [], []
    reader = csv.reader(io.StringIO(content))
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    if not rows:
        return [], []
    headers = [h.strip() for h in rows[0]]
    lines: list[str] = []
    for row in rows[1:]:
        pairs = []
        for idx, val in enumerate(row):
            col = headers[idx] if idx < len(headers) and headers[idx] else f"col_{idx + 1}"
            pairs.append(f"{col}: {val.strip()}")
        lines.append(" | ".join(pairs))
    if not lines and headers:
        lines.append("Columns: " + ", ".join(headers))
    return headers, lines


def chunk_text(
    text: str,
    source: str,
    file_type: str,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Split text into overlapping chunks preferring paragraph or sentence boundaries."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    overlap = min(chunk_overlap, max(0, chunk_size // 2))
    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    n = len(cleaned)

    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            # Prefer snapping backward to newline or period within the last 35% of window
            window_start = start + int(chunk_size * 0.65)
            snap = max(cleaned.rfind("\n", window_start, end), cleaned.rfind(". ", window_start, end))
            if snap > window_start:
                end = snap + 1
        snippet = cleaned[start:end].strip()
        if snippet:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}::chunk_{idx}",
                    source=source,
                    file_type=file_type,
                    chunk_index=idx,
                    text=snippet,
                    char_start=start,
                    char_end=end,
                )
            )
            idx += 1
        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return chunks


def _chunk_csv_lines(
    headers: list[str],
    lines: list[str],
    source: str,
    chunk_size: int = 600,
) -> list[DocumentChunk]:
    """Group CSV rows into chunks while preserving the header line in each chunk."""
    if not lines:
        return []
    header_prefix = f"CSV Columns: {', '.join(headers)}\n" if headers else ""
    chunks: list[DocumentChunk] = []
    current_lines: list[str] = []
    current_len = len(header_prefix)
    idx = 0

    for line in lines:
        if current_lines and current_len + len(line) + 1 > chunk_size:
            body = header_prefix + "\n".join(current_lines)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}::chunk_{idx}",
                    source=source,
                    file_type="csv",
                    chunk_index=idx,
                    text=body,
                )
            )
            idx += 1
            current_lines = []
            current_len = len(header_prefix)
        current_lines.append(line)
        current_len += len(line) + 1

    if current_lines:
        body = header_prefix + "\n".join(current_lines)
        chunks.append(
            DocumentChunk(
                chunk_id=f"{source}::chunk_{idx}",
                source=source,
                file_type="csv",
                chunk_index=idx,
                text=body,
            )
        )
    return chunks


def load_documents(
    doc_dir: Path,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> tuple[list[DocumentChunk], IngestionReport]:
    """Load and chunk all supported documents from doc_dir, handling messy/empty files safely."""
    if not doc_dir.exists() or not doc_dir.is_dir():
        raise FileNotFoundError(f"Document folder does not exist: {doc_dir}")

    all_files = sorted(
        p for p in doc_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    chunks: list[DocumentChunk] = []
    statuses: list[IngestionFileStatus] = []
    loaded_files = 0

    for path in all_files:
        rel_name = path.relative_to(doc_dir).as_posix()
        ext = path.suffix.lower().lstrip(".")
        try:
            if ext == "csv":
                headers, lines = _extract_csv_records(path)
                if not lines:
                    statuses.append(
                        IngestionFileStatus(
                            filename=rel_name,
                            file_type=ext,
                            status="empty",
                            message="CSV file is empty or has no rows.",
                        )
                    )
                    continue
                file_chunks = _chunk_csv_lines(headers, lines, rel_name, chunk_size=chunk_size)
                char_count = sum(len(c.text) for c in file_chunks)
            else:
                if ext == "pdf":
                    text = _extract_pdf_text(path)
                elif ext == "docx":
                    text = _extract_docx_text(path)
                else:
                    text = _read_text_with_fallback(path)

                if not text.strip():
                    statuses.append(
                        IngestionFileStatus(
                            filename=rel_name,
                            file_type=ext,
                            status="empty",
                            message="File contains no extractable text.",
                        )
                    )
                    continue
                file_chunks = chunk_text(
                    text,
                    source=rel_name,
                    file_type=ext,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                char_count = len(text)

            chunks.extend(file_chunks)
            loaded_files += 1
            statuses.append(
                IngestionFileStatus(
                    filename=rel_name,
                    file_type=ext,
                    status="ok",
                    chunks_created=len(file_chunks),
                    characters=char_count,
                )
            )
        except Exception as exc:
            statuses.append(
                IngestionFileStatus(
                    filename=rel_name,
                    file_type=ext,
                    status="error",
                    message=f"Failed to parse cleanly: {exc}",
                )
            )

    report = IngestionReport(
        doc_dir=str(doc_dir),
        total_files=len(all_files),
        loaded_files=loaded_files,
        total_chunks=len(chunks),
        files=statuses,
    )
    return chunks, report
