"""Extract a reviewable draft from an admin-supplied text PDF. Never write policies here."""
from io import BytesIO
import re

from pypdf import PdfReader

MAX_PDF_BYTES = 2 * 1024 * 1024


def draft_from_pdf(data: bytes, topics: list[str]) -> str:
    if not data.startswith(b"%PDF-"):
        raise ValueError("Choose a valid PDF.")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted or not 1 <= len(reader.pages) <= 20:
            raise ValueError
        pages = []
        for page in reader.pages:
            text = page.extract_text().strip()
            if not text or len(text) > 24000:
                raise ValueError
            pages.append(text)
    except Exception as exc:
        raise ValueError("Use an unlocked text PDF with 1–20 pages. Scanned pages need OCR first.") from exc

    # Keep standalone known headings and explicit Markdown headings. Join soft
    # line breaks so that wrapped monetary clauses still match calculator rules.
    known = {title.casefold(): title for title in topics}
    lines = []
    for line in "\n".join(pages).splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        title = re.sub(r"^##\s+", "", line)
        if title != line or title.casefold() in known:
            lines.append("## " + known.get(title.casefold(), title))
        elif not lines or lines[-1].startswith("## "):
            lines.append(line)
        else:
            lines[-1] += " " + line
    return "\n".join(lines)
