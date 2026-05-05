# Bonus Architecture - Hybrid Memory Agent

**Contributor:** Huy Huynh  
**Scope:** Minimal POC for a Vietnamese-first personal AI assistant. The code in this folder is intentionally local-first and dependency-light; the production version would replace the in-memory adapters with Qdrant and Feast from the main lab.

## Architecture

```mermaid
flowchart LR
    U[User conversation / notes / read documents] --> C[Chunking + metadata]
    C --> E[Episodic Memory Store\nVector index + BM25 index\nfiltered by user_id]
    U --> A[Recent activity events\nquery, topic, timestamp]
    A --> S[Streaming feature view\nqueries_last_hour, recent_topics]
    P[Stable profile updates\nlanguage, reading speed, affinity] --> F[Feature Store\nonline user profile]
    Q[New user query] --> R[Hybrid recall\nBM25 + vector + RRF]
    E --> R
    F --> X[Context assembler]
    S --> X
    R --> X
    X --> L[LLM final response\nVietnamese, personalized]
```

The POC has three replaceable components. `HybridMemoryAgent.remember()` chunks text, infers a topic, stores a memory row with `user_id`, and builds a lightweight vector representation. `recall()` reads user profile features, updates recent activity counters, performs hybrid retrieval over user-specific memories, and returns an assembled context string. In production, the memory adapter becomes Qdrant with payload filter `user_id = ...`; the feature adapter becomes Feast online store; the final context is sent to an LLM.

## Decision 1 - Chunking Strategy

I chose **small paragraph/token-window chunks** for episodic memory. The POC splits paragraphs and then caps each chunk at roughly 60 words. This is closer to "semantic note fragment" than whole conversation storage. The tradeoff is retrieval quality versus storage cost versus context window. Per-message chunks are precise and cheap to re-rank, but they can lose context if the useful information spans multiple turns. Whole-conversation chunks preserve narrative context, but retrieval becomes noisy: a query about Kubernetes may retrieve a 20-minute conversation because it contains one Kubernetes sentence. A semantic splitter would be better, but it needs an extra model or rules. For this POC, paragraph plus max-word chunking is the conservative middle: enough context for a useful memory, small enough that top-3 results can fit into the final prompt.

For Vietnamese users, chunking must tolerate mixed Vietnamese-English technical text: "autoscaling hạ tầng", "Kubernetes HPA", "cloud security", "IAM". The POC normalizes accents for matching but keeps original text for display. Production should use a Vietnamese tokenizer such as `pyvi` or `underthesea` for lexical search, but I would still keep code-switching tokens like `k8s`, `iam`, `zero trust`, and `autoscaling` as first-class terms. Whitespace split is acceptable for the POC; it is not enough for high-recall Vietnamese production search.

## Decision 2 - Feature Schema

I chose **tabular online features** for the stable profile and recent activity:

| Feature | Entity | TTL | Source | Use |
|---|---|---:|---|---|
| `preferred_language` | `user_id` | 30 days | profile/settings | answer style |
| `reading_speed_wpm` | `user_id` | 30 days | onboarding + behavior | summary length |
| `topic_affinity` | `user_id` | 7 days | reading history aggregate | recommendation boost |
| `active_hours` | `user_id` | 30 days | usage logs | notification timing |
| `queries_last_hour` | `user_id` | 1 hour | streaming query events | freshness/fatigue |
| `recent_topics` | `user_id` | 1 hour | streaming topic classifier | "what am I focused on?" |

The explicit tradeoff is **tabular features vs embedding features**. Embedding a user's entire preference history into one latent vector is compact and can improve personalization, but it is hard to debug and risky for privacy. A tabular schema is boring, but each feature has clear semantics, TTL, and source. That matters for grading and production: a stale `queries_last_hour` is obviously wrong, while a stale preference embedding is hard to inspect. I would add embedding preferences later as a re-ranking signal, not as the primary source of truth.

## Decision 3 - Freshness Strategy

I chose **mixed freshness by use case**, not one universal refresh policy.

1. **Saved note or new conversation memory:** sub-second write to the vector memory store. If a user explicitly saves "remember this Kubernetes note", recall should reflect it immediately. The tradeoff is higher write frequency and index churn, but user trust depends on immediate recall.
2. **Recent activity features:** streaming or near-real-time, around 1-5 minutes. `queries_last_hour` and `recent_topics` should change quickly enough for "Tôi đang quan tâm gì gần đây?" but do not need hard real-time guarantees. This balances freshness against implementation complexity.
3. **Stable profile features:** daily or weekly batch. `reading_speed_wpm`, `preferred_language`, and long-term `topic_affinity` should not jump after one query. Slow refresh reduces noise and avoids over-personalizing from a single accidental search.

This maps directly to Feast TTL thinking from the main lab: stable profile can have a long TTL, while query velocity must have a short TTL. It also maps to PIT correctness: training a recommender should join only the profile values known at the event timestamp, otherwise future preferences leak into historical examples.

## Rejected Alternative

I considered storing all episodic memory inside the feature store as a large text or embedding feature view. I rejected it because the access pattern is different. Episodic memory needs top-k similarity search, filtering, deletion, and sometimes re-indexing. Feature stores are excellent for point lookups by entity key and point-in-time joins, not for nearest-neighbor retrieval over thousands of user notes. Splitting vector memory from profile features creates two systems, but each system does the job it is good at.

I also considered using Mem0 directly. That would be faster for product development, but it hides the retrieval and feature-store mechanics this bonus is meant to demonstrate. This POC is intentionally educational: RRF, TTL, and online features are visible.

## Vietnamese Context

Vietnamese users often code-switch: "summary cloud security", "tự động scale hạ tầng", "Kubernetes deployment lỗi". A memory system should normalize accents and common English technical terms, but it must not destroy the original Vietnamese text because the LLM should answer naturally. Search should handle phonetic typos and missing accents, but privacy is equally important. For Vietnamese personal assistants, sensitive memories may include health, finance, family, or workplace data. A production system should isolate memories by `user_id`, encrypt at rest, and support deletion/export workflows aligned with privacy expectations and regulations such as Vietnam's personal data protection rules.

## What This POC Does Not Handle Yet

This POC does not implement multi-device sync, encryption at rest, deletion workflows, conflict resolution, or memory consolidation. It also does not call a real LLM; `recall()` returns the context that would be passed to the LLM. The vector representation is a transparent hashed/token vector, not a multilingual embedding model. That is acceptable for a minimal demo, but production should use Qdrant plus a multilingual embedding model such as `bge-m3`, with BM25/RRF retained for robust hybrid recall.

