"""Bonus B3 — kiểm tra wiring live mode bằng chat model giả (không mạng, không API key)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import benchmark
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


class FakeChatModel:
    """Giống giao diện `invoke` của chat model LangChain; ghi lại payload để kiểm tra context gửi đi."""

    def __init__(self, reply: str = "Đã rõ.", fail: bool = False) -> None:
        self.reply, self.fail, self.payloads = reply, fail, []

    def invoke(self, payload):
        self.payloads.append(payload)
        if self.fail:
            raise ConnectionError("provider down")
        return SimpleNamespace(content=self.reply, usage_metadata={"input_tokens": 100, "output_tokens": 7})


def make_config(tmp_path: Path):
    return replace(load_config(tmp_path), state_dir=tmp_path / "state",
                   compact_threshold_tokens=80, compact_keep_messages=2, live_mode=False)


def text_of(payload) -> str:
    return "\n".join(content for _, content in payload)


def test_force_offline_never_builds_live_model(tmp_path: Path) -> None:
    config = replace(make_config(tmp_path), live_mode=True)
    assert AdvancedAgent(config, force_offline=True).langchain_agent is None
    assert BaselineAgent(config, force_offline=True).langchain_agent is None


def test_advanced_live_sends_profile_summary_recent_and_counts_usage(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    AdvancedAgent(config, force_offline=True).reply("u", "learn", "Mình tên là Lan Anh. Mình đang sống ở Nha Trang.")

    agent = AdvancedAgent(config, force_offline=True)  # instance mới, gắn model giả
    agent.langchain_agent = model = FakeChatModel()
    result = agent.reply("u", "fresh", "Mình tên gì và đang ở đâu?")

    payload = model.payloads[-1]
    assert payload[0][0] == "system"
    assert "Lan Anh" in payload[0][1] and "Nha Trang" in payload[0][1]  # User.md đi vào prompt
    assert payload[1:] == [("human", "Mình tên gì và đang ở đâu?")]   # thread mới: chỉ message hiện tại
    assert result["mode"] == "live" and result["response"] == "Đã rõ."
    assert result["prompt_tokens"] == sum(estimate_tokens(c) for _, c in payload)
    assert agent.prompt_token_usage("fresh") == result["prompt_tokens"]
    assert agent.token_usage("fresh") == estimate_tokens("Mình tên gì và đang ở đâu?") + estimate_tokens("Đã rõ.")
    assert agent.live_usage == {"calls": 1, "errors": 0, "input_tokens": 100, "output_tokens": 7}


def test_advanced_live_long_thread_sends_summary_not_full_history(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = model = FakeChatModel()
    agent.reply("u", "long", "Mình tên là Minh Thư.")
    for i in range(10):
        agent.reply("u", "long", f"Ghi chú dài số {i} về pipeline dữ liệu và giám sát hệ thống. " * 5)
    payload = model.payloads[-1]
    assert agent.compaction_count("long") > 0
    assert "Tóm tắt phần hội thoại cũ" in payload[0][1] and "Minh Thư" in payload[0][1]
    assert len(payload) - 1 <= 2  # chỉ recent (keep_messages=2) đi kèm, không gửi lại 22 message


def test_baseline_live_sends_whole_thread_only(tmp_path: Path) -> None:
    agent = BaselineAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = model = FakeChatModel()
    agent.reply("u", "old", "Mình tên là Lan Anh.")
    agent.reply("u", "old", "Mình tên gì?")
    assert "Lan Anh" in text_of(model.payloads[-1]) and len(model.payloads[-1]) == 4  # system + u + a + u
    agent.reply("u", "new", "Mình tên gì?")
    assert "Lan Anh" not in text_of(model.payloads[-1])  # thread mới: Baseline không có lịch sử
    assert agent.live_usage["calls"] == 3 and agent.memory_file_size("u") == 0


@pytest.mark.parametrize("agent_cls", [BaselineAgent, AdvancedAgent])
def test_provider_error_falls_back_offline_and_is_counted(tmp_path: Path, agent_cls) -> None:
    agent = agent_cls(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = FakeChatModel(fail=True)
    agent.reply("u", "t", "Mình tên là Lan Anh.")
    result = agent.reply("u", "t", "Mình tên gì?")
    assert result["mode"] == "offline-fallback" and "lan anh" in result["response"].casefold()
    assert agent.live_usage["errors"] == 2 and agent.live_usage["last_error"] == "ConnectionError"


def test_live_benchmark_refuses_without_credentials(tmp_path: Path, capsys) -> None:
    assert benchmark.live_main(make_config(tmp_path)) == 2
    assert "Live mode chưa bật" in capsys.readouterr().out
