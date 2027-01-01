
from pathlib import Path
import re
import json
import hashlib
from collections import Counter


class DataFilter:

    def __init__(self):

        self.project_root = Path(__file__).resolve().parents[1]

        self.cleaned_dir = self.project_root / "data" / "cleaned"
        self.filtered_dir = self.project_root / "data" / "filtered"
        self.processed_dir = self.project_root / "data" / "processed"

        self.cleaned_file = self.cleaned_dir / "wikitext_cleaned.jsonl"
        self.filtered_file = self.filtered_dir / "wikitext_filtered.jsonl"
        self.processed_file = self.processed_dir / "wikitext_processed.jsonl"

        self.cleaned_dir.mkdir(parents=True, exist_ok=True)
        self.filtered_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.filter_config = {
            "min_chars": 200,
            "max_chars": 100000,
            "min_alpha_ratio": 0.30,
            "max_repeated_line_ratio": 0.30
        }

        self.filter_stats = {
            "input": 0,
            "min_chars": 0,
            "max_chars": 0,
            "alpha_ratio": 0,
            "repeated_lines": 0,
            "output": 0
        }

        self.pii_stats = {
            "email": 0,
            "phone": 0,
            "digits": 0
        }

        self.duplicate_count = 0

        self.email_pattern = re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        )

        self.phone_pattern = re.compile(
            r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)"
        )

        self.number_pattern = re.compile(
            r"(?<!\d)\d{6,}(?!\d)"
        )

    def load_jsonl(self, path):

        records = []

        with open(path, "r", encoding="utf-8") as f:

            for line in f:
                records.append(json.loads(line))

        return records

    def save_jsonl(self, records, path):

        with open(path, "w", encoding="utf-8") as f:

            for record in records:

                f.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

    def alphabetic_ratio(self, text):

        if not text:
            return 0.0

        alpha_count = sum(
            char.isalpha() for char in text
        )

        return alpha_count / len(text)

    def repeated_line_ratio(self, text):

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        if len(lines) <= 1:
            return 0.0

        counts = Counter(lines)

        repeated_lines = sum(
            count
            for count in counts.values()
            if count > 1
        )

        return repeated_lines / len(lines)

    def document_hash(self, text):

        normalized = text.strip().lower()

        return hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()

    def scrub_pii(self, text):

        stats = {
            "email": 0,
            "phone": 0,
            "digits": 0
        }

        text, stats["email"] = self.email_pattern.subn(
            "<EMAIL>",
            text
        )

        text, stats["phone"] = self.phone_pattern.subn(
            "<PHONE>",
            text
        )

        text, stats["digits"] = self.number_pattern.subn(
            "<NUMBER>",
            text
        )

        return text, stats

    def filter_documents(self, cleaned_docs):

        filtered_docs = []

        self.filter_stats["input"] = len(cleaned_docs)

        for doc in cleaned_docs:

            text = doc["text"]

            if len(text) < self.filter_config["min_chars"]:
                self.filter_stats["min_chars"] += 1
                continue

            if len(text) > self.filter_config["max_chars"]:
                self.filter_stats["max_chars"] += 1
                continue

            if self.alphabetic_ratio(text) < self.filter_config["min_alpha_ratio"]:
                self.filter_stats["alpha_ratio"] += 1
                continue

            if self.repeated_line_ratio(text) > self.filter_config["max_repeated_line_ratio"]:
                self.filter_stats["repeated_lines"] += 1
                continue

            filtered_docs.append(doc)

        self.filter_stats["output"] = len(filtered_docs)

        return filtered_docs

    def remove_duplicates(self, filtered_docs):

        unique_docs = []
        seen_hashes = set()

        self.duplicate_count = 0

        for doc in filtered_docs:

            text = doc["text"]

            doc_hash = self.document_hash(text)# 

            if doc_hash in seen_hashes:
                self.duplicate_count += 1
                continue

            seen_hashes.add(doc_hash)
            unique_docs.append(doc)

        return unique_docs

    def process_pii(self, unique_docs):

        final_docs = []

        for doc in unique_docs:

            cleaned_text, stats = self.scrub_pii(
                doc["text"]
            )

            for key in self.pii_stats:
                self.pii_stats[key] += stats[key]

            final_docs.append({
                "text": cleaned_text
            })

        return final_docs

    def filter(self):

        cleaned_docs = self.load_jsonl(self.cleaned_file)

        filtered_docs = self.filter_documents(cleaned_docs)

        print("Filter statistics:")
        print(self.filter_stats)

        self.save_jsonl(
            filtered_docs,
            self.filtered_file
        )

        print(f"Saved filtered data to: {self.filtered_file}")

        unique_docs = self.remove_duplicates(filtered_docs)

        print("Input documents:", len(filtered_docs))
        print("Duplicates removed:", self.duplicate_count)
        print("Unique documents:", len(unique_docs))

        final_docs = self.process_pii(unique_docs)

        print("PII matches:")
        print(self.pii_stats)

        self.save_jsonl(
            final_docs,
            self.processed_file
        )

        print(f"Final corpus saved to: {self.processed_file}")
