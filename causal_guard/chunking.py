from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Callable, Sequence


CHUNK_STRATEGIES = (
    "fixed_token",
    "sentence",
    "paragraph",
    "recursive",
    "semantic",
    "structure_aware",
)

EmbeddingFunction = Callable[[list[str]], Sequence[Sequence[float]]]


@dataclass(frozen=True, slots=True)
class TextChunk:
    chunk_id: str
    text: str
    start_token: int
    end_token: int
    start_char: int = 0
    end_char: int = 0
    strategy: str = "fixed_token"


@dataclass(frozen=True, slots=True)
class _TokenSpan:
    text: str
    start: int
    end: int


def simple_tokenize(text: str) -> list[str]:
    return [token.text for token in _token_spans(text)]


def chunk_text(
    text: str,
    *,
    chunk_size: int = 512,
    overlap: int = 64,
    prefix: str = "chunk",
    strategy: str = "structure_aware",
    semantic_threshold: float = 0.35,
    embedding_fn: EmbeddingFunction | None = None,
    source_type: str | None = None,
) -> list[TextChunk]:
    """Split text into provenance-preserving chunks.

    The default is structure-aware chunking, matching the paper.
    Semantic splitting accepts an optional embedding function; a deterministic
    hashed lexical embedding is used when no external model is configured.
    """

    normalized_strategy = strategy.lower().replace("-", "_")
    if normalized_strategy not in CHUNK_STRATEGIES:
        raise ValueError(f"Unknown chunking strategy {strategy!r}; expected one of {CHUNK_STRATEGIES}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    if not 0.0 <= semantic_threshold <= 1.0:
        raise ValueError("semantic_threshold must be between 0 and 1")

    tokens = _token_spans(text)
    if not tokens:
        return [
            TextChunk(
                chunk_id=f"{prefix}_0",
                text="",
                start_token=0,
                end_token=0,
                start_char=0,
                end_char=0,
                strategy=normalized_strategy,
            )
        ]

    boundary_levels: list[set[int]] = []
    if normalized_strategy == "sentence":
        boundary_levels = [_boundaries_from_char_spans(tokens, _sentence_spans(text))]
    elif normalized_strategy == "paragraph":
        boundary_levels = [_boundaries_from_char_spans(tokens, _paragraph_spans(text))]
    elif normalized_strategy == "recursive":
        boundary_levels = _recursive_boundary_levels(text, tokens)
    elif normalized_strategy == "semantic":
        boundary_levels = _semantic_boundary_levels(
            text,
            tokens,
            threshold=semantic_threshold,
            embedding_fn=embedding_fn,
        )
    elif normalized_strategy == "structure_aware":
        boundary_levels = _structure_boundary_levels(text, tokens, source_type=source_type)

    token_ranges = _ranges_from_boundaries(
        len(tokens),
        chunk_size=chunk_size,
        overlap=overlap,
        boundary_levels=boundary_levels,
    )
    return [
        _make_chunk(
            text,
            tokens,
            start_token,
            end_token,
            prefix=prefix,
            index=index,
            strategy=normalized_strategy,
        )
        for index, (start_token, end_token) in enumerate(token_ranges)
    ]


def _token_spans(text: str) -> list[_TokenSpan]:
    return [_TokenSpan(match.group(0), match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def _make_chunk(
    text: str,
    tokens: list[_TokenSpan],
    start_token: int,
    end_token: int,
    *,
    prefix: str,
    index: int,
    strategy: str,
) -> TextChunk:
    start_char = tokens[start_token].start
    end_char = tokens[end_token - 1].end
    return TextChunk(
        chunk_id=f"{prefix}_{index}",
        text=text[start_char:end_char],
        start_token=start_token,
        end_token=end_token,
        start_char=start_char,
        end_char=end_char,
        strategy=strategy,
    )


def _ranges_from_boundaries(
    token_count: int,
    *,
    chunk_size: int,
    overlap: int,
    boundary_levels: list[set[int]],
    minimum_fill_ratio: float = 0.5,
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < token_count:
        hard_end = min(start + chunk_size, token_count)
        if hard_end == token_count:
            end = hard_end
        else:
            minimum_end = min(hard_end, start + max(1, int(chunk_size * minimum_fill_ratio)))
            end = _preferred_boundary(boundary_levels, minimum_end=minimum_end, hard_end=hard_end)
            if end is None or end <= start:
                end = hard_end
        ranges.append((start, end))
        if end >= token_count:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return ranges


def _preferred_boundary(
    boundary_levels: list[set[int]],
    *,
    minimum_end: int,
    hard_end: int,
) -> int | None:
    for boundaries in boundary_levels:
        candidates = [boundary for boundary in boundaries if minimum_end <= boundary <= hard_end]
        if candidates:
            return max(candidates)
    return None


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    if not text:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"(?<=[.!?。！？])\s+|\n+", text):
        end = match.start()
        if text[start:end].strip():
            spans.append(_trimmed_span(text, start, end))
        start = match.end()
    if text[start:].strip():
        spans.append(_trimmed_span(text, start, len(text)))
    return spans or [_trimmed_span(text, 0, len(text))]


def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    if not text:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"\n\s*\n+", text):
        end = match.start()
        if text[start:end].strip():
            spans.append(_trimmed_span(text, start, end))
        start = match.end()
    if text[start:].strip():
        spans.append(_trimmed_span(text, start, len(text)))
    return spans or [_trimmed_span(text, 0, len(text))]


def _line_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"\n+", text):
        if text[start:match.start()].strip():
            spans.append(_trimmed_span(text, start, match.start()))
        start = match.end()
    if text[start:].strip():
        spans.append(_trimmed_span(text, start, len(text)))
    return spans


def _trimmed_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _boundaries_from_char_spans(tokens: list[_TokenSpan], spans: list[tuple[int, int]]) -> set[int]:
    token_ends = [token.end for token in tokens]
    boundaries = {bisect_right(token_ends, end) for _, end in spans}
    boundaries.discard(0)
    return boundaries


def _recursive_boundary_levels(text: str, tokens: list[_TokenSpan]) -> list[set[int]]:
    return [
        _boundaries_from_char_spans(tokens, _paragraph_spans(text)),
        _boundaries_from_char_spans(tokens, _line_spans(text)),
        _boundaries_from_char_spans(tokens, _sentence_spans(text)),
    ]


def _semantic_boundary_levels(
    text: str,
    tokens: list[_TokenSpan],
    *,
    threshold: float,
    embedding_fn: EmbeddingFunction | None,
) -> list[set[int]]:
    sentence_spans = _sentence_spans(text)
    sentence_texts = [text[start:end] for start, end in sentence_spans]
    embed = embedding_fn or _hashed_embeddings
    vectors = [list(vector) for vector in embed(sentence_texts)]
    if len(vectors) != len(sentence_spans):
        raise ValueError("embedding_fn must return one vector per sentence")
    semantic_spans: list[tuple[int, int]] = []
    for index in range(len(sentence_spans) - 1):
        if _cosine(vectors[index], vectors[index + 1]) < threshold:
            semantic_spans.append(sentence_spans[index])
    if sentence_spans:
        semantic_spans.append(sentence_spans[-1])
    return [
        _boundaries_from_char_spans(tokens, semantic_spans),
        _boundaries_from_char_spans(tokens, sentence_spans),
    ]


def _hashed_embeddings(texts: list[str], dimensions: int = 256) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        vector = [0.0] * dimensions
        words = re.findall(r"[\w-]+", text.lower())
        features = words + [f"{left}::{right}" for left, right in zip(words, words[1:])]
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, byteorder="big", signed=False)
            index = value % dimensions
            sign = 1.0 if value & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        vectors.append([value / norm for value in vector])
    return vectors


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions must match")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _structure_boundary_levels(
    text: str,
    tokens: list[_TokenSpan],
    *,
    source_type: str | None,
) -> list[set[int]]:
    detected_type = _detect_source_type(text, source_type)
    structure_spans = _structure_spans(text, detected_type)
    return [
        _boundaries_from_char_spans(tokens, structure_spans),
        *_recursive_boundary_levels(text, tokens),
    ]


def _detect_source_type(text: str, source_type: str | None) -> str:
    if source_type and source_type.lower() not in {"", "auto", "text", "plain"}:
        return source_type.lower()
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            json.loads(stripped)
            return "json"
        except json.JSONDecodeError:
            pass
    if re.search(r"</?(?:html|body|div|section|article|p|table|li)\b", text, re.IGNORECASE):
        return "html"
    if re.search(r"^(?:#{1,6}\s|```)", text, re.MULTILINE):
        return "markdown"
    if re.search(r"^(?:async\s+def|def|class|function)\s+\w+", text, re.MULTILINE):
        return "code"
    return "text"


def _structure_spans(text: str, source_type: str) -> list[tuple[int, int]]:
    if source_type in {"html", "text/html"}:
        return _spans_ending_at_matches(
            text,
            re.compile(r"</(?:p|div|section|article|li|tr|table|pre|code|h[1-6])\s*>", re.IGNORECASE),
        )
    if source_type in {"json", "application/json"}:
        return _json_top_level_spans(text)
    if source_type in {"code", "python", "javascript", "typescript"}:
        return _spans_starting_at_matches(
            text,
            re.compile(r"^(?:async\s+def|def|class|function|export\s+function)\s+\w+", re.MULTILINE),
        )
    if source_type in {"markdown", "md", "text/markdown"}:
        return _spans_starting_at_matches(text, re.compile(r"^(?:#{1,6}\s|```)", re.MULTILINE))
    return _paragraph_spans(text)


def _spans_ending_at_matches(text: str, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in pattern.finditer(text):
        end = match.end()
        if text[start:end].strip():
            spans.append(_trimmed_span(text, start, end))
        start = end
    if text[start:].strip():
        spans.append(_trimmed_span(text, start, len(text)))
    return spans or _paragraph_spans(text)


def _spans_starting_at_matches(text: str, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    starts = sorted({0, *(match.start() for match in pattern.finditer(text))})
    spans: list[tuple[int, int]] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        if text[start:end].strip():
            spans.append(_trimmed_span(text, start, end))
    return spans or _paragraph_spans(text)


def _json_top_level_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth = max(0, depth - 1)
        elif char == "," and depth == 1:
            end = index + 1
            if text[start:end].strip():
                spans.append(_trimmed_span(text, start, end))
            start = end
    if text[start:].strip():
        spans.append(_trimmed_span(text, start, len(text)))
    return spans or _paragraph_spans(text)
