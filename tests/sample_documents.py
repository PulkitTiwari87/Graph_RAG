"""Builders for real sample files used by the ingestion tests.

These write genuine .docx and .pdf bytes rather than faking the loaders, so the tests exercise
python-docx and pypdf for real. Test-only helpers: nothing in ``src/`` imports this.
"""

from __future__ import annotations

import io
from pathlib import Path


def write_docx(path: Path, paragraphs: list[str]) -> Path:
    """A real .docx with one paragraph per entry."""
    import docx

    document = docx.Document()
    for text in paragraphs:
        document.add_paragraph(text)
    document.save(str(path))
    return path


def write_pdf(path: Path, lines: list[str]) -> Path:
    """A minimal single-page PDF pypdf can extract. Empty ``lines`` gives a blank page."""
    content = (
        "BT /F1 12 Tf 72 720 Td 14 TL\n" + "".join(f"({line}) Tj T*\n" for line in lines) + "ET\n"
    )
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        " /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}endstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.StringIO()
    out.write("%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{number} 0 obj\n{body}\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n")
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n")
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    )
    path.write_bytes(out.getvalue().encode("latin-1"))
    return path


def sentences(count: int, *, filler: str = "word") -> str:
    """``count`` short sentences, for chunking and throughput tests."""
    return " ".join(f"{filler} {index} is a short sentence." for index in range(count))
