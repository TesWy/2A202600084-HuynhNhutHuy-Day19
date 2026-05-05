"""Minimal hybrid memory agent for the Day 19 bonus challenge.

Local POC: episodic memory uses transparent token vectors + BM25 + RRF, while
profile/recent activity use a small feature-store-like adapter. Production can
swap these adapters for Qdrant and Feast without changing the agent interface.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import re
import unicodedata


SYNONYMS = {
    "k8s": "kubernetes", "cluster": "kubernetes", "pod": "kubernetes",
    "autoscaling": "scale", "autoscale": "scale", "scaling": "scale",
    "mo": "scale", "rong": "scale", "infrastructure": "infra", "ha": "infra", "tang": "infra",
    "cloud": "cloud", "dam": "cloud", "may": "cloud",
    "security": "security", "bao": "security", "mat": "security", "iam": "security",
    "zero": "security", "trust": "security", "recommend": "recommend", "goi": "recommend", "y": "recommend",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for token in re.findall(r"[a-z0-9_]+", normalize(text)):
        tokens.append(token)
        if token in SYNONYMS:
            tokens.append(SYNONYMS[token])
    return tokens


def vectorize(text: str) -> dict[str, float]:
    counts = Counter(tokenize(text))
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {token: count / norm for token, count in counts.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b.get(token, 0.0) for token, weight in a.items())


def infer_topic(text: str) -> str:
    tokens = set(tokenize(text))
    if {"cloud", "security"} <= tokens:
        return "cloud_security"
    for topic in ("kubernetes", "security", "cloud", "scale", "recommend"):
        if topic in tokens:
            return topic
    return "general"


@dataclass
class Memory:
    memory_id: str
    user_id: str
    text: str
    topic: str
    created_at: str
    tokens: list[str]
    vector: dict[str, float]


@dataclass
class UserProfile:
    preferred_language: str = "vi"
    reading_speed_wpm: int = 190
    topic_affinity: str = "cloud_security"
    active_hours: str = "20:00-23:00"
    queries_last_hour: int = 0
    recent_topics: list[str] = field(default_factory=list)


class MiniFeatureStore:
    def __init__(self) -> None:
        self._profiles: dict[str, UserProfile] = {}

    def upsert_profile(self, user_id: str, **updates: object) -> None:
        profile = self._profiles.setdefault(user_id, UserProfile())
        for key, value in updates.items():
            if hasattr(profile, key):
                setattr(profile, key, value)

    def record_query(self, user_id: str, query: str) -> None:
        profile = self._profiles.setdefault(user_id, UserProfile())
        profile.queries_last_hour += 1
        topic = infer_topic(query)
        if topic != "general":
            profile.recent_topics = ([topic] + profile.recent_topics)[:5]

    def online_features(self, user_id: str) -> UserProfile:
        return self._profiles.setdefault(user_id, UserProfile())


class HybridMemoryAgent:
    def __init__(self, top_k: int = 3, rrf_k: int = 60) -> None:
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.memories: list[Memory] = []
        self.features = MiniFeatureStore()

    def upsert_profile(self, user_id: str = "u_001", **updates: object) -> None:
        self.features.upsert_profile(user_id, **updates)

    def remember(self, text: str, user_id: str = "u_001") -> None:
        """Add a new piece of episodic memory for this user."""
        for chunk in self._chunk(text):
            memory_id = f"mem_{len(self.memories) + 1:04d}"
            self.memories.append(Memory(
                memory_id=memory_id,
                user_id=user_id,
                text=chunk,
                topic=infer_topic(chunk),
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                tokens=tokenize(chunk),
                vector=vectorize(chunk),
            ))

    def recall(self, query: str, user_id: str = "u_001") -> str:
        """Retrieve top-K memories + user profile features and assemble context."""
        self.features.record_query(user_id, query)
        profile = self.features.online_features(user_id)
        memories = [m for m in self.memories if m.user_id == user_id]
        ranked_ids = self._rrf(query, memories)
        top = sorted([m for m in memories if m.memory_id in ranked_ids], key=lambda m: ranked_ids.index(m.memory_id))

        lines = [
            f"Query: {query}",
            "User profile features:",
            f"- preferred_language={profile.preferred_language}",
            f"- reading_speed_wpm={profile.reading_speed_wpm}",
            f"- topic_affinity={profile.topic_affinity}",
            f"- active_hours={profile.active_hours}",
            "Recent activity features:",
            f"- queries_last_hour={profile.queries_last_hour}",
            f"- recent_topics={', '.join(profile.recent_topics) or 'none'}",
            "Top episodic memories (hybrid BM25 + vector via RRF):",
        ]
        lines.extend(f"{i}. [{m.topic}] {m.text}" for i, m in enumerate(top, start=1))
        if not top:
            lines.append("- No memory found for this user.")
        lines.append("LLM instruction: answer in Vietnamese, using only the profile and memories above.")
        return "\n".join(lines)

    def _chunk(self, text: str, max_words: int = 60) -> list[str]:
        chunks: list[str] = []
        for paragraph in [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()] or [text.strip()]:
            words = paragraph.split()
            chunks.extend(" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words))
        return [chunk for chunk in chunks if chunk]

    def _rrf(self, query: str, memories: list[Memory]) -> list[str]:
        scores: dict[str, float] = {}
        for ranking in (self._rank_keyword(query, memories), self._rank_vector(query, memories)):
            for rank, memory in enumerate(ranking, start=1):
                scores[memory.memory_id] = scores.get(memory.memory_id, 0.0) + 1.0 / (self.rrf_k + rank)
        return [memory_id for memory_id, _ in sorted(scores.items(), key=lambda item: -item[1])[:self.top_k]]

    def _rank_vector(self, query: str, memories: list[Memory]) -> list[Memory]:
        q_vec = vectorize(query)
        return sorted(memories, key=lambda memory: cosine(q_vec, memory.vector), reverse=True)

    def _rank_keyword(self, query: str, memories: list[Memory]) -> list[Memory]:
        query_tokens = tokenize(query)
        if not memories or not query_tokens:
            return memories
        doc_freq = Counter(token for memory in memories for token in set(memory.tokens))
        avg_len = sum(len(memory.tokens) for memory in memories) / len(memories)

        def bm25(memory: Memory) -> float:
            counts = Counter(memory.tokens)
            score = 0.0
            for token in query_tokens:
                if token not in counts:
                    continue
                idf = math.log(1 + (len(memories) - doc_freq[token] + 0.5) / (doc_freq[token] + 0.5))
                tf = counts[token]
                score += idf * (tf * 2.5) / (tf + 1.5 * (1 - 0.75 + 0.75 * len(memory.tokens) / avg_len))
            return score

        return sorted(memories, key=bm25, reverse=True)


if __name__ == "__main__":
    agent = HybridMemoryAgent()
    agent.upsert_profile("u_001", topic_affinity="cloud_security", queries_last_hour=2)
    agent.remember("User read a Kubernetes autoscaling note and a cloud security checklist.", "u_001")
    print(agent.recall("What do I remember about Kubernetes?", "u_001"))
