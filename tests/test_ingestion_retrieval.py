"""Tests for multi-format ingestion (PDF, TXT, MD, CSV, DOCX, messy/empty) and hybrid retrieval."""

from pathlib import Path

from docx import Document
from reportlab.pdfgen import canvas

from forgeai.ingestion import load_documents
from forgeai.retrieval import HybridRetriever


def _make_sample_pdf(path: Path, text: str) -> None:
    c = canvas.Canvas(str(path))
    c.drawString(72, 720, text)
    c.save()


def _make_sample_docx(path: Path, text: str) -> None:
    doc = Document()
    doc.add_paragraph(text)
    doc.save(str(path))


def test_multiformat_ingestion_and_messy_files(tmp_path: Path) -> None:
    (tmp_path / "policy.txt").write_text(
        "Shore staff annual leave is 24 days per year. Probation notice period is 14 days.",
        encoding="utf-8",
    )
    (tmp_path / "travel.md").write_text(
        "# Travel Policy\nMeal cap is USD 45 per day with valid itemized receipts.",
        encoding="utf-8",
    )
    (tmp_path / "parts.csv").write_text(
        "part_id,name,price_usd,lead_time_days\nMP-101,Fuel Injector Nozzle,420,7\nMP-202,Cooling Pump Seal,85,3\n",
        encoding="utf-8",
    )
    _make_sample_pdf(tmp_path / "safety.pdf", "Hard hats and steel-toe boots are mandatory in drydock.")
    _make_sample_docx(tmp_path / "onboarding.docx", "IT laptop provisioning takes 2 business days.")
    # Empty & corrupt files should be handled gracefully without crashing
    (tmp_path / "empty.txt").write_text("   \n\t ", encoding="utf-8")
    (tmp_path / "corrupt.pdf").write_bytes(b"%PDF-1.4\nnot-a-real-pdf-stream\x00\xff")

    chunks, report = load_documents(tmp_path, chunk_size=400, chunk_overlap=50)
    assert report.total_files == 7
    assert report.loaded_files >= 5
    assert any(f.filename == "empty.txt" and f.status == "empty" for f in report.files)
    assert len(chunks) >= 5

    retriever = HybridRetriever(chunks, hybrid_weight=0.55)
    hits = retriever.retrieve("What is the price of Fuel Injector Nozzle MP-101?", top_k=2)
    assert hits
    assert hits[0].chunk.source == "parts.csv"
    assert "420" in hits[0].chunk.text
