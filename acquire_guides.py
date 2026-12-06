"""Copy the official Lab 02-08 Markdown guides from a local course clone."""
from pathlib import Path
import argparse
import shutil

REPO_URL = "https://github.com/7ossam-amir/csai302-course.git"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="../csai302-course", help="Path to a cloned course repository")
    parser.add_argument("--output", default="data/guides")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    out = Path(args.output).resolve()
    if not repo.exists():
        raise SystemExit(f"Course repository not found: {repo}\nClone it first: git clone {REPO_URL}")
    out.mkdir(parents=True, exist_ok=True)
    copied = []
    for lab in range(2, 9):
        source = repo / "labs" / f"lab{lab:02d}" / "README.md"
        if source.is_file():
            target_dir = out / f"lab{lab:02d}"
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / "README.md"
            shutil.copy2(source, target)
            copied.append(str(target.relative_to(out)))
    if not copied:
        raise SystemExit("No labs/lab02..lab08/README.md files were found. Check the course repository version and paths.")
    print(f"Copied {len(copied)} guide(s):")
    for path in copied:
        print(f"  {path}")

if __name__ == "__main__":
    main()
