from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, extract_profile_updates


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập: state nằm trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("thu_ha") == ""
    assert store.file_size("thu_ha") == 0

    path = store.write_text("thu_ha", "- location: Cần Thơ\n- note: Cần Thơ\n")
    store.write_text("quang", "- location: Vũng Tàu\n")
    assert path == store.path_for("thu_ha") and path.name == "User.md"
    assert path.resolve().is_relative_to((tmp_path / "profiles").resolve())

    # edit chỉ thay đúng lần xuất hiện đầu tiên; chuỗi không có -> False, nội dung giữ nguyên
    assert store.edit_text("thu_ha", "Cần Thơ", "Quy Nhơn") is True
    assert store.read_text("thu_ha") == "- location: Quy Nhơn\n- note: Cần Thơ\n"
    assert store.edit_text("thu_ha", "Hải Phòng", "x") is False
    assert store.read_text("thu_ha") == "- location: Quy Nhơn\n- note: Cần Thơ\n"

    # user khác không bị ảnh hưởng; instance mới đọc lại được từ đĩa; size = bytes UTF-8
    assert store.read_text("quang") == "- location: Vũng Tàu\n"
    assert UserProfileStore(tmp_path / "profiles").read_text("thu_ha").startswith("- location: Quy Nhơn")
    assert store.file_size("thu_ha") == len("- location: Quy Nhơn\n- note: Cần Thơ\n".encode("utf-8"))

    # upsert: correction thay fact cũ thay vì thêm dòng mới
    store.upsert_facts("quang", {"location": "Hội An"})
    assert store.facts("quang") == {"location": "Hội An"}

    # ID không an toàn bị từ chối; hai ID chỉ khác hoa/thường không dùng chung file (Windows)
    for bad in ("../escape", "a/b", "C:\\x", ".."):
        with pytest.raises(ValueError):
            store.path_for(bad)
    assert store.path_for("Alice") != store.path_for("alice")


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    manager.append("t1", "user", "Mình tên là Thu Hà. Mình đang sống ở Cần Thơ.")
    for i in range(8):
        manager.append("t1", "user", f"Đoạn bối cảnh dài số {i} về hệ thống dữ liệu và pipeline. " * 4)
    manager.append("t1", "user", "tin gần nhất A")
    manager.append("t1", "assistant", "tin gần nhất B")

    ctx = manager.context("t1")
    # recent giữ đúng nội dung + thứ tự + role
    assert ctx["messages"] == [
        {"role": "user", "content": "tin gần nhất A"},
        {"role": "assistant", "content": "tin gần nhất B"},
    ]
    # nén nhiều lần nhưng fact ở message đầu tiên vẫn còn trong summary (kế thừa summary cũ)
    assert manager.compaction_count("t1") >= 2
    assert ctx["compactions"] == manager.compaction_count("t1")
    assert "thu hà" in norm(ctx["summary"]) and "cần thơ" in norm(ctx["summary"])
    # summary ngắn hơn hẳn phần lịch sử bị thay
    replaced = sum(len(f"Đoạn bối cảnh dài số {i} về hệ thống dữ liệu và pipeline. " * 4) for i in range(8))
    assert len(ctx["summary"]) < replaced / 2
    # thread khác độc lập; thread ngắn không compact
    manager.append("t2", "user", "ngắn")
    assert manager.compaction_count("t2") == 0 and manager.context("t2")["summary"] == ""


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    teach = [
        "Chào bạn, mình tên là Thu Hà.",
        "Mình đang sống ở Cần Thơ và làm data engineer.",
        "Mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Quy Nhơn.",
        "Vũng Tàu chỉ là nơi đi công tác tuần trước thôi.",
        "Data scientist chỉ là câu đùa của sếp, nghề của mình vẫn là data engineer.",
        "Mình có sống ở Cần Thơ không?",
    ]
    for message in teach:
        advanced.reply("thu_ha", "learn", message)
        baseline.reply("thu_ha", "learn", message)
    advanced.reply("quang", "learn", "Mình tên là Quang. Mình ở Hải Phòng.")

    question = "Tên mình là gì, hiện mình ở đâu và làm nghề gì?"
    restarted = AdvancedAgent(config, force_offline=True)  # instance mới, chỉ dùng chung state_dir
    answer = norm(restarted.reply("thu_ha", "fresh", question)["response"])
    assert "thu hà" in answer and "quy nhơn" in answer and "data engineer" in answer
    for stale in ("cần thơ", "vũng tàu", "data scientist", "quang", "hải phòng"):
        assert stale not in answer

    # Baseline: nhớ trong thread cũ, quên ở thread mới, không ghi file hồ sơ
    assert "thu hà" in norm(baseline.reply("thu_ha", "learn", question)["response"])
    assert "thu hà" not in norm(baseline.reply("thu_ha", "fresh", question)["response"])
    assert baseline.memory_file_size("thu_ha") == 0
    assert extract_profile_updates("Mình có sống ở Cần Thơ không?") == {}


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("reader", "long", "Mình tên là Minh Thư.")
    baseline.reply("reader", "long", "Mình tên là Minh Thư.")
    for i in range(30):
        text = f"Ghi chú vận hành số {i}: log, metric, alert và dashboard của pipeline dữ liệu. " * 5
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    base_load = baseline.prompt_token_usage("long")
    adv_load = advanced.prompt_token_usage("long")
    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert 0 < adv_load < base_load / 2
    # Token hội thoại không đổi bản chất: cả hai đều đếm user + assistant mỗi lượt
    assert advanced.token_usage("long") > 0 and baseline.token_usage("long") > 0
    # Nén không làm mất fact: vẫn trả lời được tên trong cùng thread dài
    assert "minh thư" in norm(advanced.reply("reader", "long", "Mình tên gì?")["response"])
