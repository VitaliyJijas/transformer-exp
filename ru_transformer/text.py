from fractions import Fraction
from hashlib import blake2b
import re
import unicodedata

WORD = re.compile(r"[^\W_]+", re.UNICODE)
INVISIBLE = str.maketrans("", "", "\u200b\u200e\u200f\ufeff")


def clean_text(text: str, min_chars: int) -> str | None:
    text = unicodedata.normalize("NFKC", text).translate(INVISIBLE)
    text = " ".join(text.split())
    return text if len(text) >= min_chars and WORD.search(text) else None


def shingles(text: str) -> list[int]:
    words = WORD.findall(text.casefold())
    width = min(len(words), 3)
    return sorted({
        int.from_bytes(
            blake2b("\x1f".join(words[i:i + width]).encode("utf-8"), digest_size=8).digest(),
            "big",
            signed=True,
        )
        for i in range(len(words) - width + 1)
    })


def prefix_size(size: int, threshold: Fraction) -> int:
    minimum_overlap = (size * threshold.numerator + threshold.denominator - 1) // threshold.denominator
    return size - minimum_overlap + 1
