"""Turn raw Project Gutenberg books into train.txt and val.txt."""
import re
import unicodedata
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data")
VAL_BOOK = "persuasion.txt"  # one whole book, never used for training

REPLACEMENTS = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                "\u2014": "--", "\u2013": "-", "_": ""}


def strip_license(text):
    start = re.search(r"\*\*\* ?START OF TH.*?\*\*\*", text, re.S)
    end = re.search(r"\*\*\* ?END OF TH", text)
    if not (start and end):
        raise ValueError("Gutenberg START/END markers not found")
    return text[start.end():end.start()]


def clean(text):
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n"))
    text = strip_license(text)
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)
    # Remove [bracketed notes], innermost first, so nested ones go too
    count = 1
    while count:
        text, count = re.subn(r"\[[^\[\]]*\]", "", text)
    text = re.sub(r"(?im)^[ \t]*(chapter|volume)[ \t]+[\dIVXLC]+\.?[ \t]*$", "", text)
    paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [" ".join(p.split()) for p in paragraphs]                # join broken lines
    # Short pieces with no closing punctuation are usually titles or contents lines
    paragraphs = [p for p in paragraphs
                  if p and (len(p) > 60 or p.rstrip('"\')').endswith((".", "!", "?", ",", ":", ";", "-")))]
    text = "\n\n".join(paragraphs)

    # Pride and Prejudice: cut the preface before the story and the printer's note after it
    openings = list(re.finditer("It is a truth universally acknowledged", text, re.I))
    if openings:
        text = text[openings[-1].start():]
        last = "means of uniting them."
        if last in text:
            text = text[:text.index(last) + len(last)]
    return text + "\n"


def main():
    train_parts = []
    files = sorted(RAW.glob("*.txt"))
    if not (RAW / VAL_BOOK).exists():
        raise SystemExit(f"Put the validation book at {RAW / VAL_BOOK}")
    for path in files:
        raw = path.read_text(encoding="utf-8-sig")
        result = clean(raw)
        print(f"{path.name}: {len(raw):,} -> {len(result):,} characters")
        if path.name == VAL_BOOK:
            (OUT / "val.txt").write_text(result, encoding="utf-8")
        else:
            train_parts.append(result)
    if not train_parts:
        raise SystemExit("Add at least one training book to data/raw/")
    (OUT / "train.txt").write_text("\n".join(train_parts), encoding="utf-8")


if __name__ == "__main__":
    main()
