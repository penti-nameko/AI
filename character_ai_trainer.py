"""Small character-dialogue data collector, analyzer, and trainer.

This is not a full human-level LLM.  It is a practical, local baseline that:
1. collects candidate web text for a character description,
2. extracts dialogue-like sentences,
3. scores them against user-provided traits,
4. trains a lightweight retrieval model, and
5. chats by returning the closest learned line.

Use only content you have the right to process, respect robots.txt / terms of
service, and review scraped data before training.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import parse_qs, quote_plus, unquote, urlparse
from urllib.robotparser import RobotFileParser

import html
import math
from html.parser import HTMLParser
from urllib.request import Request, urlopen

USER_AGENT = "CharacterAITrainer/0.2 (+https://example.local)"
PLACEHOLDER_NAMES = {"YOUR_CHARACTER_NAME", "[YOUR_CHARACTER_NAME]", "キャラ名"}
DIALOGUE_RE = re.compile(r"[「\"']([^「」\"']{8,220})[」\"']")
SENTENCE_RE = re.compile(r"(?<=[。.!?！？])\s+")


@dataclass
class CandidateLine:
    text: str
    source_url: str
    score: float
    matched_traits: list[str]


class VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hidden_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self.hidden_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self.hidden_depth:
            self.hidden_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self.hidden_depth:
            self.parts.append(data)


def fetch_url(url: str, timeout: int) -> str:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset, errors="replace")


def extract_visible_text(markup: str) -> str:
    parser = VisibleTextParser()
    parser.feed(markup)
    return " ".join(html.unescape(" ".join(parser.parts)).split())


def normalize_result_url(href: str) -> str | None:
    """Normalize direct and DuckDuckGo redirect result URLs."""
    href = html.unescape(href)
    parsed = urlparse(href)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        redirected = parse_qs(parsed.query).get("uddg", [""])[0]
        href = unquote(redirected)
    if href.startswith("//"):
        href = "https:" + href
    return href if href.startswith(("http://", "https://")) else None


def char_ngrams(text: str, min_n: int = 2, max_n: int = 5) -> list[str]:
    padded = f" {text} "
    return [padded[i : i + n] for n in range(min_n, max_n + 1) for i in range(max(0, len(padded) - n + 1))]


def tfidf_vector(text: str, idf: dict[str, float]) -> dict[str, float]:
    counts: dict[str, int] = {}
    for term in char_ngrams(text):
        if term in idf:
            counts[term] = counts.get(term, 0) + 1
    total = sum(counts.values()) or 1
    return {term: (count / total) * idf[term] for term, count in counts.items()}


def cosine(left: dict[str, float], right: dict[str, float]) -> float:
    numerator = sum(value * right.get(term, 0.0) for term, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


class WebCollector:
    """Fetches search-result pages and extracts dialogue-like snippets."""

    def __init__(self, delay_seconds: float = 1.0, timeout: int = 10) -> None:
        self.delay_seconds = delay_seconds
        self.timeout = timeout

    def search_urls(self, query: str, limit: int = 8) -> list[str]:
        """Return URLs from DuckDuckGo's HTML endpoint.

        The endpoint is simple enough for experiments, but it can still change
        or block automated traffic.  For reliable production collection, swap
        this method for a licensed search API.
        """
        url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
        text = fetch_url(url, self.timeout)
        urls: list[str] = []
        for href in re.findall(r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"', text):
            normalized = normalize_result_url(href)
            if normalized and normalized not in urls:
                urls.append(normalized)
            if len(urls) >= limit:
                break
        return urls

    def allowed_by_robots(self, url: str) -> bool:
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return False
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        parser = RobotFileParser(robots_url)
        try:
            parser.read()
        except Exception:
            return False
        return parser.can_fetch(USER_AGENT, url)

    def fetch_text(self, url: str) -> str:
        if not self.allowed_by_robots(url):
            raise PermissionError(f"robots.txt disallows fetching: {url}")
        return extract_visible_text(fetch_url(url, self.timeout))

    def collect(self, character: str, traits: list[str], limit: int = 20) -> list[CandidateLine]:
        queries = [
            f"{character} セリフ 口調",
            f"{character} インタビュー 発言",
            f"{character} {' '.join(traits)} 会話",
        ]
        candidates: list[CandidateLine] = []
        seen: set[str] = set()
        for query in queries:
            for url in self.search_urls(query):
                if len(candidates) >= limit:
                    return candidates
                try:
                    text = self.fetch_text(url)
                except Exception:
                    continue
                time.sleep(self.delay_seconds)
                for line in extract_dialogue(text):
                    if line in seen:
                        continue
                    seen.add(line)
                    score, matched = score_line(line, traits)
                    candidates.append(CandidateLine(line, url, score, matched))
        return sorted(candidates, key=lambda item: item.score, reverse=True)[:limit]


def extract_dialogue(text: str) -> list[str]:
    """Extract quoted or sentence-like candidate dialogue from raw text."""
    quoted = [match.group(1).strip() for match in DIALOGUE_RE.finditer(text)]
    if quoted:
        return quoted
    return [part.strip() for part in SENTENCE_RE.split(text) if 8 <= len(part.strip()) <= 220]


def score_line(line: str, traits: Iterable[str]) -> tuple[float, list[str]]:
    """Score a line by keyword traits and dialogue naturalness heuristics."""
    matched = [trait for trait in traits if trait and trait.lower() in line.lower()]
    score = len(matched) * 2.0
    score += 0.5 if re.search(r"[?？!！]", line) else 0.0
    score += 0.3 if re.search(r"(です|ます|だよ|かな|ね|さ)", line) else 0.0
    score -= 0.5 if re.search(r"(利用規約|cookie|広告|ログイン)", line, re.I) else 0.0
    return score, matched


class RetrievalDialogueModel:
    """Tiny trainable baseline that retrieves the closest learned line."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.idf: dict[str, float] = {}
        self.vectors: list[dict[str, float]] = []

    def train(self, lines: list[str]) -> None:
        cleaned = [line.strip() for line in lines if line.strip()]
        if not cleaned:
            raise ValueError("training lines are empty")
        self.lines = cleaned
        document_terms = [set(char_ngrams(line)) for line in cleaned]
        all_terms = sorted(set().union(*document_terms))
        self.idf = {
            term: math.log((1 + len(cleaned)) / (1 + sum(term in doc for doc in document_terms))) + 1
            for term in all_terms
        }
        self.vectors = [tfidf_vector(line, self.idf) for line in cleaned]

    def reply(self, user_message: str) -> str:
        if not self.vectors:
            raise RuntimeError("model is not trained")
        query = tfidf_vector(user_message, self.idf)
        index = max(range(len(self.vectors)), key=lambda i: cosine(query, self.vectors[i]))
        return self.lines[index]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"lines": self.lines}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RetrievalDialogueModel":
        model = cls()
        payload = json.loads(path.read_text(encoding="utf-8"))
        model.train(payload["lines"])
        return model


def lines_to_candidates(lines: list[str], traits: Iterable[str], source_url: str = "manual") -> list[CandidateLine]:
    candidates: list[CandidateLine] = []
    seen: set[str] = set()
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line in seen:
            continue
        seen.add(line)
        score, matched = score_line(line, traits)
        candidates.append(CandidateLine(line, source_url, score, matched))
    return sorted(candidates, key=lambda item: item.score, reverse=True)


def save_candidates(path: Path, candidates: list[CandidateLine]) -> None:
    path.write_text(
        json.dumps([asdict(candidate) for candidate in candidates], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_candidate_lines(path: Path, minimum_score: float = 0.0) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [item["text"] for item in data if item.get("score", 0.0) >= minimum_score]


def validate_character_name(character: str) -> None:
    if character.strip() in PLACEHOLDER_NAMES or "YOUR_CHARACTER_NAME" in character:
        raise ValueError(
            "--character には [YOUR_CHARACTER_NAME] ではなく、作りたい人格の説明を入れてください。"
            "例: --character '明るくて少し皮肉屋の案内役'"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect, analyze, train, and chat with a small character-style dialogue model."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect", help="Search web pages and save candidate lines")
    collect.add_argument("--character", required=True, help="Character/persona name or description")
    collect.add_argument("--trait", action="append", default=[], help="Trait keyword; repeatable")
    collect.add_argument("--limit", type=int, default=20)
    collect.add_argument("--out", type=Path, default=Path("data/candidates.json"))

    seed = subparsers.add_parser("seed", help="Create candidates from manually written example lines")
    seed.add_argument("--line", action="append", required=True, help="Example utterance; repeatable")
    seed.add_argument("--trait", action="append", default=[], help="Trait keyword; repeatable")
    seed.add_argument("--out", type=Path, default=Path("data/candidates.json"))

    train = subparsers.add_parser("train", help="Train a retrieval model from reviewed candidates")
    train.add_argument("--input", type=Path, default=Path("data/candidates.json"))
    train.add_argument("--min-score", type=float, default=0.0)
    train.add_argument("--model", type=Path, default=Path("models/dialogue.json"))

    chat = subparsers.add_parser("chat", help="Reply to one message using the trained model")
    chat.add_argument("--model", type=Path, default=Path("models/dialogue.json"))
    chat.add_argument("message")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.command == "collect":
            validate_character_name(args.character)
            candidates = WebCollector().collect(args.character, args.trait, args.limit)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save_candidates(args.out, candidates)
            print(f"saved {len(candidates)} candidates to {args.out}")
            if not candidates:
                print(
                    "候補が 0 件でした。まず `seed --line ...` で手書き例文を入れるか、"
                    "--character に具体的な人格説明を入れて再実行してください。",
                    file=sys.stderr,
                )
        elif args.command == "seed":
            candidates = lines_to_candidates(args.line, args.trait)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save_candidates(args.out, candidates)
            print(f"saved {len(candidates)} manual candidates to {args.out}")
        elif args.command == "train":
            lines = load_candidate_lines(args.input, args.min_score)
            model = RetrievalDialogueModel()
            model.train(lines)
            args.model.parent.mkdir(parents=True, exist_ok=True)
            model.save(args.model)
            print(f"trained on {len(lines)} lines; saved {args.model}")
        elif args.command == "chat":
            model = RetrievalDialogueModel.load(args.model)
            print(textwrap.fill(model.reply(args.message), width=80))
    except Exception as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
