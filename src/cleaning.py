
from pathlib import Path
import re
import json
import unicodedata
import html

class DataCleaner:

    def __init__(self):

        self.project_root = Path(__file__).resolve().parents[1]

        self.raw_dir = self.project_root / "data" / "raw"
        self.cleaned_dir = self.project_root / "data" / "cleaned"

        self.raw_file = self.raw_dir / "wikitext_train.jsonl"
        self.cleaned_file = self.cleaned_dir / "wikitext_cleaned.jsonl"

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cleaned_dir.mkdir(parents=True, exist_ok=True)

        self.cleaning_stats = {
            "input": 0,
            "output": 0,
            "empty_removed": 0
        }

    def load_jsonl(self, path):

        records = []

        with open(path, "r", encoding="utf-8") as f:

            for line in f:
                records.append(json.loads(line))

        return records

    def remove_html(self, text):

        text = re.sub(r"<[^>]+>", " ", text) # <d> " "

        return text

    def normalize_unicode(self, text):

        return unicodedata.normalize("NFKC", text)

    def remove_control_characters(self, text):

        return "".join(
            char for char in text
            if char in "\n\t" or not unicodedata.category(char).startswith("C")
        )

    def normalize_whitespace(self, text):

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text)

        return text.strip()

    def clean_text(self, text):

        text = html.unescape(text)
        text = self.remove_html(text)
        text = self.normalize_unicode(text)
        text = self.remove_control_characters(text)
        text = self.normalize_whitespace(text)

        return text

    def clean(self):

        raw_docs = self.load_jsonl(self.raw_file)

        print("Number of raw documents:", len(raw_docs))

        raw_chars = sum(len(doc["text"]) for doc in raw_docs)

        print("Raw documents:", len(raw_docs))
        print("Raw characters:", raw_chars)
        print(
            "Raw size MB:",
            round(self.raw_file.stat().st_size / (1024**2), 2)
        )

        cleaned_docs = []

        for doc in raw_docs:

            self.cleaning_stats["input"] += 1

            original_text = doc["text"]
            cleaned_text = self.clean_text(original_text)

            if not cleaned_text:
                self.cleaning_stats["empty_removed"] += 1
                continue

            cleaned_docs.append({
                "text": cleaned_text
            })

        self.cleaning_stats["output"] = len(cleaned_docs)

        print(self.cleaning_stats)

        with open(self.cleaned_file, "w", encoding="utf-8") as f:

            for doc in cleaned_docs:

                f.write(
                    json.dumps(doc, ensure_ascii=False) + "\n"
                )

        print(f"Saved cleaned data to: {self.cleaned_file}")
