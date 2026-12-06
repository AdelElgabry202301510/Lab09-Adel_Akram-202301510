from dataclasses import dataclass
from pathlib import Path
import re

@dataclass
class Chunk:
    chunk_id: str
    source_path: str
    heading: str
    text: str


def chunk_markdown(text: str, source_path: str, chunk_size: int = 150, overlap: int = 30):
    """Split Markdown into word windows while carrying the current section heading."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    sections = []
    heading = "Document"
    body_lines = []
    for line in text.splitlines():
        match = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            if body_lines:
                sections.append((heading, "\n".join(body_lines)))
                body_lines = []
            heading = match.group(2).strip()
        else:
            body_lines.append(line)
    if body_lines:
        sections.append((heading, "\n".join(body_lines)))
    if not sections and text.strip():
        sections = [("Document", text)]

    chunks = []
    step = chunk_size - overlap
    for section_heading, body in sections:
        words = body.split()
        if not words:
            continue
        for start in range(0, len(words), step):
            window = words[start:start + chunk_size]
            if not window:
                continue
            content = " ".join(window).strip()
            if content:
                chunk_id = f"{Path(source_path).as_posix()}::chunk-{len(chunks) + 1:04d}"
                chunks.append(Chunk(chunk_id, Path(source_path).as_posix(), section_heading, content))
            if start + chunk_size >= len(words):
                break
    return chunks
