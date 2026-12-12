"""Splitting an answer into sentence-level claims, and putting it back together.

Citation markers are removed before sentences are split, because spaCy splits
"capital [1]." into "capital" and "[1].". Each marker remembers where it stood and
goes back to the sentence there. A marker right after a sentence's final period,
as in "capital.[1] It", belongs to that sentence.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from grounded_qa.config import SplitterConfig
from grounded_qa.types import Claim, ClaimStatus, ScoredPassage

logger = logging.getLogger(__name__)

# [1], [1][3], [1, 3] and [1; 3]. Not [a] or [citation needed].
CITATION = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")
BULLET = re.compile(r"^(?:[-*•‣▪●]|\d{1,2}[.)])\s+")
WORD = re.compile(r"\w+")
FINAL_PUNCTUATION = re.compile(r"[.!?]+[\"'”’)\]]*$")

# A period after these words does not end a sentence (regex splitter only).
ABBREVIATIONS = frozenset(
    """mr mrs ms dr prof sr jr st mt ft vs no nos vol pp fig al approx dept est gen gov
    col capt lt sgt rev inc ltd co corp bros jan feb mar apr jun jul aug sep sept oct nov
    dec e.g i.e cf ca""".split()
)
INITIALS = re.compile(r"(?:[A-Za-z]\.)+")  # J. and U.S. and a.m.
BOUNDARY = re.compile(r"[.!?]+[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9])")

Span = tuple[int, int]
SentenceSplit = Callable[[str], list[Span]]


@dataclass
class _Piece:
    """A sentence, or sentences merged so far, inside one block."""

    text: str
    citations: list[int]
    sentence_index: int


@dataclass
class _Block:
    """A paragraph or one list item."""

    text: str
    bullet: bool
    pieces: list[_Piece] = field(default_factory=list)


class ClaimSplitter(ABC):
    """Turns answer text into claims that can be checked one at a time."""

    @abstractmethod
    def split(self, text: str, evidence: Sequence[ScoredPassage]) -> list[Claim]:
        """Return the claims in order of appearance, with `claim_id` from 0.

        Citation numbers refer to `evidence`, numbered from 1 as in the prompt.
        """


class SentenceSplitter(ClaimSplitter):
    """One claim per sentence, with short fragments merged into a neighbour.

    Uses spaCy when `spacy_model` is set and installed, and the regex splitter
    otherwise. `backend` says which one runs, because their splits can differ.
    """

    def __init__(self, config: SplitterConfig) -> None:
        self.config = config
        self.backend, self._split_sentences = load_sentence_splitter(config.spacy_model)

    def split(self, text: str, evidence: Sequence[ScoredPassage]) -> list[Claim]:
        passage_ids = [hit.passage.passage_id for hit in evidence]
        claims: list[Claim] = []
        sentence_index = 0
        for block in split_blocks(text):
            clean, markers = remove_citations(block.text)
            spans = [
                span for span in self._split_sentences(clean) if WORD.search(clean[slice(*span)])
            ]
            for start, end in spans:
                block.pieces.append(_Piece(tidy(clean[start:end]), [], sentence_index))
                sentence_index += 1
            for position, numbers in markers:
                if block.pieces:
                    block.pieces[owner(spans, position)].citations += numbers
            for piece in merge_short(block.pieces, self.config.min_claim_words):
                claims.append(make_claim(len(claims), piece, block.bullet, passage_ids))
        return claims


class AtomicClaimSplitter(ClaimSplitter):
    """Not implemented, on purpose.

    Decomposing sentences into atomic facts would need an LLM call per sentence
    and multiply verifier calls by the number of facts. The MiniCheck paper (Tang,
    Laban and Durrett, EMNLP 2024, section 7.1) found no clear indication that
    decomposition consistently improves fact-checking accuracy, with typically
    2-4 atomic facts per claim, so 2-4 times the checking cost.
    """

    def __init__(self, config: SplitterConfig) -> None:
        raise NotImplementedError(
            "granularity: atomic is not implemented; see AtomicClaimSplitter for why"
        )

    def split(self, text: str, evidence: Sequence[ScoredPassage]) -> list[Claim]:
        raise NotImplementedError


def build_splitter(config: SplitterConfig) -> ClaimSplitter:
    """Create the splitter for the configured granularity."""
    if config.granularity == "atomic":
        return AtomicClaimSplitter(config)
    return SentenceSplitter(config)


def parse_claim(
    text: str,
    claim_id: int,
    sentence_index: int,
    passage_ids: Sequence[str],
    bullet: bool = False,
) -> Claim | None:
    """Turn one generated sentence into a claim, or None if it has no words.

    Everything in `text` becomes one claim, even several sentences, so that a
    rewrite replaces exactly the claim it was asked to replace. A leading list
    marker is dropped. Citation numbers refer to `passage_ids`, from [1].
    """
    stripped = text.strip()
    marker = BULLET.match(stripped)
    clean, markers = remove_citations(stripped[marker.end() :] if marker else stripped)
    clean = tidy(clean)
    if not WORD.search(clean):
        return None
    numbers = [number for _, found in markers for number in found]
    return make_claim(claim_id, _Piece(clean, numbers, sentence_index), bullet, passage_ids)


def reassemble(claims: Sequence[Claim]) -> str:
    """Rebuild an answer from the claims that are not deleted, with their citations.

    Citations go before the final punctuation, as the prompt asks: "Paris [1]."
    Consecutive prose claims share a paragraph; list items get a line each.
    """
    lines: list[str] = []
    paragraph: list[str] = []
    for claim in claims:
        if claim.status is ClaimStatus.DELETED:
            continue
        sentence = with_citations(claim.text, claim.citations)
        if claim.bullet:
            if paragraph:
                lines.append(" ".join(paragraph))
                paragraph = []
            lines.append(f"- {sentence}")
        else:
            paragraph.append(sentence)
    if paragraph:
        lines.append(" ".join(paragraph))
    return "\n".join(lines)


def with_citations(text: str, citations: Sequence[int]) -> str:
    """Put citation markers back before a sentence's final punctuation."""
    if not citations:
        return text
    markers = "".join(f"[{number}]" for number in citations)
    ending = FINAL_PUNCTUATION.search(text)
    if ending is None:
        return f"{text} {markers}"
    return f"{text[: ending.start()].rstrip()} {markers}{ending.group()}"


def split_blocks(text: str) -> list[_Block]:
    """Split text into paragraphs and list items, dropping the bullet markers.

    An indented line continues the item above it. Any other line after a list item
    starts a new paragraph, and blank lines end paragraphs.
    """
    blocks: list[_Block] = []
    current: _Block | None = None
    for line in text.splitlines():
        stripped = line.strip()
        bullet = BULLET.match(stripped)
        if not stripped:
            current = None
        elif bullet:
            current = _Block(stripped[bullet.end() :], bullet=True)
            blocks.append(current)
        elif current is not None and (not current.bullet or line[:1].isspace()):
            current.text = f"{current.text} {stripped}"
        else:
            current = _Block(stripped, bullet=False)
            blocks.append(current)
    return blocks


def remove_citations(text: str) -> tuple[str, list[tuple[int, list[int]]]]:
    """Remove citation markers, returning the clean text and where each marker was.

    A marker is removed with the spaces before it, so it sits right after the text it
    follows; at the start of the text, with the spaces after it.
    """
    pieces: list[str] = []
    markers: list[tuple[int, list[int]]] = []
    length, last = 0, 0
    for match in CITATION.finditer(text):
        before = text[last : match.start()]
        kept = before.rstrip() if pieces or before.strip() else ""
        pieces.append(kept)
        length += len(kept)
        markers.append((length, [int(number) for number in re.findall(r"\d+", match.group(1))]))
        last = match.end()
    rest = text[last:]
    pieces.append(rest.lstrip() if not "".join(pieces).strip() else rest)
    return "".join(pieces), markers


def owner(spans: Sequence[Span], position: int) -> int:
    """Return the sentence a marker belongs to: the last one starting at or before it."""
    index = 0
    for number, (start, _) in enumerate(spans):
        if start <= position:
            index = number
    return index


def merge_short(pieces: list[_Piece], min_words: int) -> list[_Piece]:
    """Merge sentences under `min_words` words into the previous one in the block.

    A short first sentence joins the next one instead. A block with only a short
    sentence keeps it: "Paris [1]." is a real answer.
    """
    merged: list[_Piece] = []
    for piece in pieces:
        if merged and word_count(piece.text) < min_words:
            merged[-1] = join(merged[-1], piece)
        else:
            merged.append(piece)
    if len(merged) > 1 and word_count(merged[0].text) < min_words:
        merged[:2] = [join(merged[0], merged[1])]
    return merged


def join(first: _Piece, second: _Piece) -> _Piece:
    """Concatenate two pieces, keeping the first one's position."""
    return _Piece(
        f"{first.text} {second.text}", first.citations + second.citations, first.sentence_index
    )


def make_claim(claim_id: int, piece: _Piece, bullet: bool, passage_ids: Sequence[str]) -> Claim:
    """Resolve citation numbers to passage ids and build the claim."""
    numbers = tuple(dict.fromkeys(piece.citations))
    valid = [number for number in numbers if 1 <= number <= len(passage_ids)]
    return Claim(
        claim_id=claim_id,
        text=piece.text,
        cited_passage_ids=tuple(dict.fromkeys(passage_ids[number - 1] for number in valid)),
        sentence_index=piece.sentence_index,
        citations=numbers,
        invalid_citations=tuple(number for number in numbers if number not in valid),
        bullet=bullet,
    )


def word_count(text: str) -> int:
    """Count words, ignoring punctuation."""
    return len(WORD.findall(text))


def tidy(text: str) -> str:
    """Collapse whitespace and remove spaces before punctuation."""
    return re.sub(r"\s+([.,;:!?)])", r"\1", " ".join(text.split()))


def load_sentence_splitter(model: str | None) -> tuple[str, SentenceSplit]:
    """Return the backend name and a function that finds sentence spans.

    A configured spaCy model that is not installed falls back to the regex
    splitter with a warning, and `backend` reports it.
    """
    if model is None:
        return "regex", regex_sentences
    try:
        import spacy

        nlp = spacy.load(model, exclude=["ner", "lemmatizer", "textcat"])
    except OSError:
        logger.warning(
            "spaCy model %s is not installed; using the regex splitter. "
            "Install it with: python -m spacy download %s",
            model,
            model,
        )
        return "regex", regex_sentences

    def spacy_sentences(text: str) -> list[Span]:
        return [(sentence.start_char, sentence.end_char) for sentence in nlp(text).sents]

    return f"spacy:{model}", spacy_sentences


def regex_sentences(text: str) -> list[Span]:
    """Find sentence spans with punctuation rules that respect common abbreviations.

    A boundary is a final mark followed by space and a capital, digit or opening
    quote. Decimals such as 3.5 never match, because no space follows the period.
    """
    spans: list[Span] = []
    start = 0
    for match in BOUNDARY.finditer(text):
        if match.group().startswith(".") and is_abbreviation(text[start : match.start()]):
            continue
        end = match.start() + len(match.group().rstrip())
        spans.append((start, end))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text.rstrip())))
    return spans


def is_abbreviation(before: str) -> bool:
    """Whether the word before a period is an abbreviation or an initial."""
    words = before.split()
    if not words:
        return False
    word = words[-1].lstrip("(\"'")
    return word.lower() in ABBREVIATIONS or bool(INITIALS.fullmatch(word + "."))
