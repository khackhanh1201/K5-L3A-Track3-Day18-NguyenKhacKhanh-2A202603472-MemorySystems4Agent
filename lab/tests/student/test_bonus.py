"""Bonus B1 (confidence threshold) và B2 (memory decay) — test xác định, offline."""
from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import combined_confidence, extract_profile_candidates, extract_profile_updates

FILLER = "Hôm nay mình đọc thêm tài liệu về pipeline dữ liệu."


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_agent(tmp_path: Path, threshold: float = 0.7, ttl: int | None = None) -> AdvancedAgent:
    config = replace(
        load_config(tmp_path),
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        confidence_threshold=threshold,
        live_mode=False,
    )
    agent = AdvancedAgent(config, force_offline=True)
    agent.decay_ttl_turns = ttl
    return agent


def ask(agent: AdvancedAgent, user: str, thread: str, question: str) -> str:
    return norm(agent.reply(user, thread, question)["response"])


# --------------------------------------------------------------------------- B1


def test_b1_confidence_scores_explicit_vs_hedged() -> None:
    explicit = extract_profile_candidates("Mình đang sống ở Huế.")
    hedged = extract_profile_candidates("Hình như tháng sau mình sẽ chuyển ra Hà Nội.")
    assert [(c.field, c.value, c.confidence) for c in explicit] == [("location", "Huế", 0.9)]
    assert [(c.field, c.value, c.hedged) for c in hedged] == [("location", "Hà Nội", True)]
    assert hedged[0].confidence < 0.7
    # API cũ lọc theo ngưỡng mặc định: câu rào đón không thành fact
    assert extract_profile_updates("Hình như tháng sau mình sẽ chuyển ra Hà Nội.") == {}
    assert extract_profile_updates("Hình như tháng sau mình sẽ chuyển ra Hà Nội.", threshold=0.0) == {"location": "Hà Nội"}
    assert combined_confidence(0.45, 2) < 0.7 <= combined_confidence(0.45, 3)


def test_b1_threshold_blocks_hedged_fact_before_vs_after(tmp_path: Path) -> None:
    teach = ["Mình đang sống ở Huế.", "Có lẽ mình sẽ chuyển ra Hà Nội."]
    before = make_agent(tmp_path / "before", threshold=0.0)  # "trước": ghi mọi ứng viên
    after = make_agent(tmp_path / "after", threshold=0.7)
    for message in teach:
        before.reply("u", "learn", message)
        after.reply("u", "learn", message)
    assert "hà nội" in ask(before, "u", "q", "Mình đang ở đâu?")
    answer = ask(AdvancedAgent(after.config, force_offline=True), "u", "q", "Mình đang ở đâu?")
    assert "huế" in answer and "hà nội" not in answer
    pending = after.profile_store.read_meta("u")["pending"]
    assert pending["location=Hà Nội"]["mentions"] == 1


def test_b1_repetition_promotes_pending_and_explicit_update_wins(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    hedged = "Chắc là mình thích uống trà sữa."
    agent.reply("u", "learn", hedged)
    agent.reply("u", "learn", hedged)
    assert "trà sữa" not in ask(agent, "u", "q1", "Đồ uống yêu thích của mình là gì?")
    agent.reply("u", "learn", hedged)  # lần 3: 1-(0.55)^3 = 0.83 >= 0.7
    assert "trà sữa" in ask(agent, "u", "q2", "Đồ uống yêu thích của mình là gì?")
    assert agent.profile_store.read_meta("u")["pending"] == {}
    # câu khẳng định tường minh vẫn ghi ngay (threshold không chặn correction thật)
    agent.reply("u", "learn", "Đồ uống yêu thích của mình là trà đá.")
    assert agent.profile_store.facts("u")["favorite_drink"] == "trà đá"


# --------------------------------------------------------------------------- B2


def test_b2_decay_off_keeps_facts(tmp_path: Path) -> None:
    agent = make_agent(tmp_path, ttl=None)
    agent.reply("u", "learn", "Mình tên là Gia Huy. Mình đang sống ở Đà Lạt.")
    for _ in range(20):
        agent.reply("u", "learn", FILLER)
    assert agent.profile_store.facts("u")["location"] == "Đà Lạt"
    assert not agent.profile_store.meta_path("u").exists()  # mặc định không tạo file phụ


def test_b2_ttl_archives_stale_fact_but_keeps_pinned_name(tmp_path: Path) -> None:
    agent = make_agent(tmp_path, ttl=3)
    agent.reply("u", "learn", "Mình tên là Gia Huy. Mình đang sống ở Đà Lạt.")  # clock 1
    for _ in range(3):  # clock 2..4: khoảng cách 3 = TTL, chưa quá hạn
        agent.reply("u", "learn", FILLER)
    assert "location" in agent.profile_store.facts("u")
    agent.reply("u", "learn", FILLER)  # clock 5: 5 - 1 = 4 > 3 -> decay
    facts = agent.profile_store.facts("u")
    assert "location" not in facts and facts["name"] == "Gia Huy"
    assert agent.archived_fields("u")["location"]["value"] == "Đà Lạt"
    # cùng thread đã compact: summary còn "location=Đà Lạt" nhưng không được hồi sinh fact đã decay
    answer = ask(agent, "u", "learn", "Tên mình là gì và mình đang ở đâu?")
    assert "gia huy" in answer and "đà lạt" not in answer


def test_b2_frequency_extends_window_and_remention_revives(tmp_path: Path) -> None:
    agent = make_agent(tmp_path, ttl=3)
    agent.reply("u", "learn", "Mình đang sống ở Đà Lạt.")  # clock 1, mentions 1
    agent.reply("u", "learn", "Mình vẫn sống ở Đà Lạt.")   # clock 2, mentions 2 -> cửa sổ 6
    agent.reply("u", "learn", "Mình làm data engineer.")   # clock 3, mentions 1 -> cửa sổ 3
    for _ in range(5):  # clock 4..8
        agent.reply("u", "learn", FILLER)
    facts = agent.profile_store.facts("u")
    assert facts.get("location") == "Đà Lạt"   # 8 - 2 = 6 <= 6
    assert "profession" not in facts            # 8 - 3 = 5 > 3
    agent.reply("u", "learn", "Mình làm data engineer.")
    assert agent.profile_store.facts("u")["profession"] == "data engineer"
    assert "profession" not in agent.archived_fields("u")
