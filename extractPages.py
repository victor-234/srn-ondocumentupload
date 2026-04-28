import re
import json
import unicodedata
import requests
import fitz  # pymupdf
from pathlib import Path

PDF_BASE_URL = "https://db.srnav.com/storage/v1/object/public/document-pdfs"


def extract_pages(document_id: str) -> list[dict]:
    """Downloads the PDF for document_id and returns per-page text as a list of dicts."""
    url = f"{PDF_BASE_URL}/{document_id}.pdf"
    response = requests.get(url)
    response.raise_for_status()

    doc = fitz.open(stream=response.content, filetype="pdf")
    pages = []
    for page in doc:
        raw = re.sub(r"[\n\t]+", " ", page.get_text("text")).strip()
        text = "".join(c for c in raw if unicodedata.category(c) not in ("Cc", "Cf"))
        text = text.replace("€", "EUR")
        text = unicodedata.normalize("NFKD", text)
        text = text.encode("ascii", errors="ignore").decode("ascii")
        text = re.sub(r"\s+", " ", text)
        text = text.strip()
        pages.append({"page_number": page.number + 1, "content": text})
    doc.close()

    return pages


if __name__ == "__main__":
    import sys

    document_id = sys.argv[1] if len(sys.argv) > 1 else "6143b7ac-63a8-44c3-894a-b13225726009"
    pages = extract_pages(document_id)
    print(f"Extracted {len(pages)} pages")

    out_path = Path(__file__).parent / f"{document_id}_pages.json"
    with open(out_path, "w") as f:
        json.dump(pages, f, indent=2)
    print(f"Saved to {out_path}")
