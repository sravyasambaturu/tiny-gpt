"""For the clean-vs-raw experiment: join the raw TRAINING books, leaving the validation book out."""
from pathlib import Path

from clean import RAW, VAL_BOOK

parts = [p.read_text(encoding="utf-8-sig") for p in sorted(RAW.glob("*.txt")) if p.name != VAL_BOOK]
Path("data/train_raw.txt").write_text("\n".join(parts), encoding="utf-8")
