from pathlib import Path
from .chunking import chunk_markdown


def load_markdown_chunks(root: str, chunk_size: int = 150, overlap: int = 30):
    root_path = Path(root)
    files = sorted(root_path.rglob("*.md")) if root_path.exists() else []
    chunks = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        relative = path.relative_to(root_path).as_posix()
        chunks.extend(chunk_markdown(text, relative, chunk_size, overlap))
    if not chunks:
        raise FileNotFoundError(f"No non-empty Markdown chunks found under: {root_path.resolve()}")
    return chunks
