from __future__ import annotations

import json
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

QUALITY_FORMULA = (
    "quality = 3 × coverage + 1 × [không có cụm 'chưa có thông tin'/'không biết'] "
    "+ 1 × [ngắn gọn: 1–80 token]; coverage = số chuỗi kỳ vọng xuất hiện / tổng; response rỗng = 0"
)

_UNCERTAIN = ("chưa có thông tin", "không biết", "chưa rõ")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of conversations")
    return data


def _hits(answer: str, expected: list[str]) -> int:
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có (expected rỗng = 0)."""

    if not expected:
        return 0.0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic 0–5 (xem QUALITY_FORMULA). Không phải đánh giá ngữ nghĩa của LLM thật."""

    if not (answer or "").strip():
        return 0.0
    coverage = _hits(answer, expected) / len(expected) if expected else 0.0
    confident = 0.0 if any(marker in _norm(answer) for marker in _UNCERTAIN) else 1.0
    concise = 1.0 if 0 < estimate_tokens(answer) <= 80 else 0.0
    return round(max(0.0, min(5.0, 3 * coverage + confident + concise)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua toàn bộ suite theo giao thức thống nhất.

    - Mỗi conversation: nạp `turns` vào training thread riêng, rồi hỏi NGAY từng câu recall,
      mỗi câu một thread mới chưa có message nào.
    - Chỉ đưa `question` vào agent; `expected_contains` chỉ dùng trong hàm chấm.
    - Token / prompt / compaction cộng trên mọi training + recall thread; memory growth trên mọi user.
    """

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for index, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = conv.get("id", f"conv{index}")
        train_thread = f"{agent_name}:{index:03d}:{conv_id}:train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)
        for q_index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{agent_name}:{index:03d}:{conv_id}:recall:{q_index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    def average(values: list[float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=average(recall_scores),
        response_quality=average(quality_scores),
        memory_growth_bytes=sum(agent.memory_file_size(u) - size_before[u] for u in users),
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|"]
    for row in rows:
        values = (
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        )
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _suite_stats(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c["turns"]) for c in conversations)
    recalls = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"{len(conversations)} conversation, {turns} lượt, {recalls} câu recall"


def run_suite(conversations: list[dict[str, Any]], config) -> list[BenchmarkRow]:
    rows = []
    for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        # State tạm mới cho từng agent của từng suite: chạy lại luôn bắt đầu sạch, tự dọn khi xong.
        with tempfile.TemporaryDirectory(prefix=f"day18-{name.lower()}-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp), live_mode=False)
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return rows


# ---------------------------------------------------------------------------
# Bonus: đối chứng B1 (confidence threshold) và B2 (memory decay)
# ---------------------------------------------------------------------------

# Kịch bản ngoài dataset: (message dạy, câu hỏi kiểm tra ở thread mới, phải có, không được có).
B1_SCENARIO = (
    ("Mình tên là Bảo Ngọc. Mình đang sống ở Huế và làm data engineer.",
     "Hiện tại mình đang ở đâu?", ["Huế"], []),
    ("Hình như tháng sau mình sẽ chuyển ra Hà Nội, nhưng chưa chắc.",
     "Hiện tại mình đang ở đâu?", ["Huế"], ["Hà Nội"]),
    ("Có lẽ mình sẽ chuyển sang làm product manager.",
     "Mình làm nghề gì?", ["data engineer"], ["product manager"]),
    ("Chắc là mình thích uống trà sữa.",
     "Đồ uống yêu thích của mình là gì?", ["chưa có thông tin"], ["trà sữa"]),
    ("Chắc là mình thích uống trà sữa.",  # lần 2 -> noisy-OR 1-(1-0.45)^2 = 0.6975 < 0.7, vẫn pending
     "Đồ uống yêu thích của mình là gì?", ["chưa có thông tin"], ["trà sữa"]),
    ("Chắc là mình thích uống trà sữa.",  # lần 3 -> 1-(1-0.45)^3 = 0.834 >= 0.7, được ghi
     "Đồ uống yêu thích của mình là gì?", ["trà sữa"], []),
    ("Giờ mình đã chuyển ra sống ở Hà Nội rồi.",
     "Hiện tại mình đang ở đâu?", ["Hà Nội"], ["Huế"]),
)


def _fresh_agent(config, tmp: str, threshold: float | None = None, ttl: int | None = None) -> AdvancedAgent:
    cfg = replace(config, state_dir=Path(tmp), live_mode=False)
    if threshold is not None:
        cfg = replace(cfg, confidence_threshold=threshold)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.decay_ttl_turns = ttl
    return agent


def bonus_b1(config) -> str:
    out = [f"## B1 — Confidence threshold (kịch bản ngoài dataset, {len(B1_SCENARIO)} checkpoint ở thread mới)", ""]
    out.append("| Threshold | Checkpoint đúng | Câu rào đón ghi ngay vào User.md | Update thật được ghi | Chi tiết |")
    out.append("|---:|---:|---:|---:|---|")
    for threshold in (0.0, config.confidence_threshold):
        with tempfile.TemporaryDirectory() as tmp:
            agent = _fresh_agent(config, tmp, threshold=threshold)
            passed, details, wrong_writes = 0, [], 0
            for step, (teach, question, must, forbid) in enumerate(B1_SCENARIO, 1):
                written = agent.reply("bao_ngoc", f"b1-teach-{step}", teach)["profile_updates"]
                if step in (2, 3, 4):  # lần đầu gặp mỗi câu rào đón
                    wrong_writes += int(bool(written))
                answer = _norm(agent.reply("bao_ngoc", f"b1-check-{step}", question)["response"])
                ok = all(_norm(m) in answer for m in must) and not any(_norm(f) in answer for f in forbid)
                passed += ok
                details.append(f"{step}{'✓' if ok else '✗'}")
            real_update = "hà nội" in _norm(agent.profile_store.facts("bao_ngoc").get("location", ""))
            out.append(f"| {threshold:.1f} | {passed}/{len(B1_SCENARIO)} | {wrong_writes} | "
                       f"{'có' if real_update else 'không'} | {' '.join(details)} |")
    out.append("")
    out.append("Không hồi quy trên dataset (cùng giao thức CP4, Advanced):")
    out.append("")
    out.append("| Threshold | Standard recall | Stress recall | Standard memory (bytes) | Stress memory (bytes) |")
    out.append("|---:|---:|---:|---:|---:|")
    data_dir = config.base_dir / "lab" / "raw-data"
    standard = load_conversations(data_dir / "conversations.json")
    stress = load_conversations(data_dir / "advanced_long_context.json")
    for threshold in (0.0, config.confidence_threshold):
        cells = []
        for conversations in (standard, stress):
            with tempfile.TemporaryDirectory() as tmp:
                agent = _fresh_agent(config, tmp, threshold=threshold)
                cells.append(run_agent_benchmark("Advanced", agent, conversations, agent.config))
        out.append(f"| {threshold:.1f} | {cells[0].recall_score:.3f} | {cells[1].recall_score:.3f} | "
                   f"{cells[0].memory_growth_bytes} | {cells[1].memory_growth_bytes} |")
    return "\n".join(out)


def bonus_b2(config) -> str:
    data_dir = config.base_dir / "lab" / "raw-data"
    standard = load_conversations(data_dir / "conversations.json")
    out = ["## B2 — Memory decay (Standard, Advanced; đồng hồ = số lượt user, cửa sổ = TTL × min(số lần nhắc, 3))", ""]
    out.append("| TTL (lượt) | Recall | Prompt tokens processed | Memory growth (bytes) | Field bị decay cuối suite |")
    out.append("|---|---:|---:|---:|---|")
    for ttl in (None, 60, 30, 15):
        with tempfile.TemporaryDirectory() as tmp:
            agent = _fresh_agent(config, tmp, ttl=ttl)
            row = run_agent_benchmark("Advanced", agent, standard, agent.config)
            archived = ", ".join(sorted(agent.archived_fields("dungct"))) or "—"
            out.append(f"| {'tắt' if ttl is None else ttl} | {row.recall_score:.3f} | {row.prompt_tokens_processed} | "
                       f"{row.memory_growth_bytes} | {archived} |")
    return "\n".join(out)


def live_main(config, suite_filter: str = "all") -> int:
    """Bonus B3: chạy cùng giao thức CP4 với LLM thật, in kèm bảng offline để đối chiếu.

    Chỉ in provider/model và số token; không bao giờ in API key hay base URL.
    """

    if not config.live_mode:
        print("Live mode chưa bật. Trong .env ở root cần: LLM_PROVIDER, LLM_MODEL, API key của provider "
              "và LAB_FORCE_OFFLINE=0 (xem lab/config/env.example). Core vẫn chạy offline.")
        return 2
    # Preflight: một lời gọi nhỏ trước khi chạy cả suite, để key sai / hết quota dừng ngay
    # thay vì tạo hàng trăm lượt fallback trông như kết quả live.
    from model_provider import build_chat_model

    try:
        build_chat_model(config.model).invoke([("human", "ping")])
    except Exception as exc:  # noqa: BLE001
        body = getattr(exc, "body", None)
        code = body.get("code") if isinstance(body, dict) else None
        print(f"Preflight live thất bại: {type(exc).__name__} (status={getattr(exc, 'status_code', None)}, "
              f"code={code}). Kiểm tra API key/quota; không chạy benchmark live.")
        return 3
    data_dir = config.base_dir / "lab" / "raw-data"
    suites = [
        ("standard", "Standard benchmark", data_dir / "conversations.json"),
        ("stress", "Long-Context Stress benchmark", data_dir / "advanced_long_context.json"),
    ]
    print("# Day18 Track3 — Live vs offline (bonus B3)")
    print(f"provider={config.model.provider}, model={config.model.model_name}, "
          f"temperature={config.model.temperature}; secret không được in ra log")
    print("Prompt tokens processed = ước lượng ceil(len/4) trên đúng nội dung gửi đi (so được với offline); "
          "Provider input/output = số token provider báo trong usage_metadata.")
    for key, title, path in suites:
        if suite_filter not in ("all", key):
            continue
        conversations = load_conversations(path)
        rows, usage_lines = [], []
        for mode in ("offline", "live"):
            for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                with tempfile.TemporaryDirectory(prefix=f"day18-{mode}-") as tmp:
                    cfg = replace(config, state_dir=Path(tmp), live_mode=(mode == "live"))
                    agent = agent_cls(cfg, force_offline=(mode == "offline"))
                    started = time.perf_counter()
                    row = run_agent_benchmark(f"{name} ({mode})", agent, conversations, cfg)
                    elapsed = time.perf_counter() - started
                    rows.append(row)
                    if mode == "live":
                        u = agent.live_usage
                        usage_lines.append(
                            f"| {name} | {u['calls']} | {u['errors']} | {u['input_tokens']} | {u['output_tokens']} | "
                            f"{elapsed:.1f} | {u.get('last_error', '—')} |"
                        )
        print()
        print(f"## {title} ({_suite_stats(conversations)})")
        print()
        print(format_rows(rows))
        print()
        print("| Live agent | Calls | Errors (fallback offline) | Provider input tokens | Provider output tokens | Thời gian (s) | Lỗi cuối |")
        print("|---|---:|---:|---:|---:|---:|---|")
        print("\n".join(usage_lines))
    return 0


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    if "--live" in sys.argv[1:]:
        suite = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--suite=")), "all")
        raise SystemExit(live_main(config, suite))
    if "--bonus" in sys.argv[1:]:
        print("# Day18 Track3 — Bonus B1/B2 (offline, deterministic)")
        print(f"confidence: explicit=0.9, liked=0.8, weak=0.75, hedge ×0.5; threshold mặc định "
              f"{config.confidence_threshold}; nhắc lại gộp noisy-OR 1-(1-c)^n")
        print()
        print(bonus_b1(config))
        print()
        print(bonus_b2(config))
        return
    data_dir = config.base_dir / "lab" / "raw-data"
    suites = (
        ("Standard benchmark", load_conversations(data_dir / "conversations.json")),
        ("Long-Context Stress benchmark", load_conversations(data_dir / "advanced_long_context.json")),
    )
    print("# Day18 Track3 — Memory benchmark (offline, deterministic)")
    print(f"compact_threshold_tokens={config.compact_threshold_tokens}, "
          f"compact_keep_messages={config.compact_keep_messages}, estimator=ceil(len(strip)/4)")
    print(f"Response quality: {QUALITY_FORMULA}")
    for title, conversations in suites:
        print()
        print(f"## {title} ({_suite_stats(conversations)})")
        print()
        print(format_rows(run_suite(conversations, config)))


if __name__ == "__main__":
    main()
