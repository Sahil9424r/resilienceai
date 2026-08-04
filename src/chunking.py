"""
Splits markdown SOP documents into section-level chunks using the
'## SECTION-ID: Title' header pattern, and attaches document metadata.
"""
import os
import re
import glob
import pandas as pd

from src.config import DOCS_DIR, DATA_DIR

SECTION_PATTERN = r"##\s+([A-Z]+-\d+):\s+(.+)"


def chunk_markdown_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    matches = list(re.finditer(SECTION_PATTERN, text))
    chunks = []
    for i, match in enumerate(matches):
        section_id = match.group(1)
        title = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()

        chunks.append({
            "section_id": section_id,
            "title": title,
            "content": content,
            "file_name": os.path.basename(filepath),
        })
    return chunks


def load_all_chunks(docs_dir=DOCS_DIR):
    all_chunks = []
    for filepath in sorted(glob.glob(os.path.join(docs_dir, "*.md"))):
        all_chunks.extend(chunk_markdown_file(filepath))
    return all_chunks


def attach_metadata(chunks, data_dir=DATA_DIR):
    metadata_df = pd.read_csv(os.path.join(data_dir, "source_metadata.csv"))
    lookup = metadata_df.set_index("file_name").to_dict(orient="index")

    for chunk in chunks:
        meta = lookup.get(chunk["file_name"], {})
        chunk["document_id"] = meta.get("document_id", "UNKNOWN")
        chunk["document_title"] = meta.get("title", chunk["file_name"])
        chunk["department"] = meta.get("department", "")
    return chunks


def get_chunks():
    """Convenience entry point: load + enrich all chunks."""
    chunks = load_all_chunks()
    chunks = attach_metadata(chunks)
    return chunks
