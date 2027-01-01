import json
import os
from pathlib import Path

# src/utils.py -> src -> llm_project
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ProjectPaths:
    def __init__(self, root=PROJECT_ROOT):
        self.root = Path(root)

        self.raw_dir = self.root / "data" / "raw"
        self.cleaned_dir = self.root / "data" / "cleaned"
        self.processed_dir = self.root / "data" / "processed"

        self.raw_file = self.raw_dir / "wikitext_train.jsonl"
        self.cleaned_file = self.cleaned_dir / "wikitext_cleaned.jsonl"
        self.processed_file = self.processed_dir / "wikitext_processed.jsonl"

    def create_folders(self):
        for folder in [self.raw_dir, self.cleaned_dir, self.processed_dir]:
            folder.mkdir(parents=True, exist_ok=True)


def load_jsonl(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"Fayl topilmadi: {path}. Oldingi scriptni ishga tushiring.")

    docs = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))

    return docs


def save_jsonl(docs, path):
    with open(path, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(f"Saqlandi: {path}")


def print_memory_usage():
    try:
        import psutil
    except ImportError:
        print("psutil o'rnatilmagan: pip install psutil")
        return

    vm = psutil.virtual_memory()
    print(f"Jami: {vm.total / 1024**3:.1f} GB")
    print(f"Bo'sh: {vm.available / 1024**3:.1f} GB")
    print(f"Band: {vm.percent}%")
    print(f"Kernel: {psutil.Process(os.getpid()).memory_info().rss / 1024**3:.2f} GB")