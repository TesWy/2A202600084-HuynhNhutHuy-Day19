"""Run the bonus HybridMemoryAgent demo.

Usage:
    python bonus/demo.py
"""

from __future__ import annotations

from agent import HybridMemoryAgent


def build_agent() -> HybridMemoryAgent:
    agent = HybridMemoryAgent(top_k=3)
    agent.upsert_profile(
        "u_001",
        preferred_language="vi/en mix",
        reading_speed_wpm=185,
        topic_affinity="cloud_security",
        active_hours="21:00-23:30",
        queries_last_hour=6,
        recent_topics=["kubernetes", "cloud_security", "autoscaling"],
    )

    seed_memories = [
        "Tôi đã đọc note về Kubernetes HPA, pod autoscaling, request/limit CPU và cách scale cluster khi traffic tăng đột biến.",
        "Tài liệu cloud security nhấn mạnh IAM least privilege, zero trust, audit log và rotate secret định kỳ cho production.",
        "Một bài về autoscaling hạ tầng giải thích load balancer, queue depth, cache hit rate và cách mở rộng service theo lưu lượng.",
        "User thích tài liệu ngắn, có checklist triển khai, ví dụ command line và phần cảnh báo lỗi thường gặp.",
        "Gần đây user hỏi nhiều về bảo mật cloud, Kubernetes deployment và cách tóm tắt tài liệu kỹ thuật tiếng Anh sang tiếng Việt.",
    ]
    for memory in seed_memories:
        agent.remember(memory, user_id="u_001")
    return agent


def main() -> int:
    agent = build_agent()
    queries = [
        "Tôi đã đọc gì về Kubernetes?",
        "Recommend đọc gì tiếp",
        "Tôi đang quan tâm gì gần đây?",
        "Tài liệu về tự động mở rộng hạ tầng?",
        "Cho tôi summary cloud security",
    ]

    for i, query in enumerate(queries, start=1):
        print("=" * 80)
        print(f"DEMO QUERY {i}: {query}")
        print("-" * 80)
        print(agent.recall(query, user_id="u_001"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
