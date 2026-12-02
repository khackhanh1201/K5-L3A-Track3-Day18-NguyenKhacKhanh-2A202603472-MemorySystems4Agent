from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    LIVE_INSTRUCTIONS,
    SYSTEM_PROMPT,
    answer_from_facts,
    estimate_tokens,
    facts_from_messages,
    live_reply,
    new_live_usage,
)
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Lịch sử được giữ theo từng (user, thread); thread mới bắt đầu trống.
    - Không có `User.md`, không compact: mỗi lượt gửi lại TOÀN BỘ lịch sử thread vào prompt.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        # Phiên theo thread_id -> các key (user, thread) dùng thread đó, để counter đọc theo thread_id.
        self._thread_keys: dict[str, list[str]] = {}

        # Bonus B3: live mode chỉ bật khi không ép offline và config có provider + credentials.
        self.live_usage = new_live_usage()
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        # Hai user khác nhau dùng cùng tên thread vẫn không thấy lịch sử của nhau.
        return f"{user_id}\x1f{thread_id}"

    def _session(self, user_id: str, thread_id: str) -> SessionState:
        key = self._key(user_id, thread_id)
        if key not in self.sessions:
            self.sessions[key] = SessionState()
            self._thread_keys.setdefault(thread_id, []).append(key)
        return self.sessions[key]

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) + thông tin đếm token của lượt."""

        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(thread_id, message, user_id=user_id)

    def token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[k].token_usage for k in self._thread_keys.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[k].prompt_tokens_processed for k in self._thread_keys.get(thread_id, []))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str, user_id: str = "default") -> dict[str, Any]:
        """Đường offline xác định.

        1. Append user message vào lịch sử thread.
        2. Prompt lượt này = system + toàn bộ lịch sử thread (đã gồm message hiện tại đúng một lần).
        3. Sinh câu trả lời chỉ từ fact trích được trong CHÍNH thread này.
        4. Append assistant, cộng token hội thoại (user + assistant).
        """

        session = self._session(user_id, thread_id)
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = estimate_tokens(SYSTEM_PROMPT) + sum(
            estimate_tokens(m["content"]) for m in session.messages
        )
        facts = facts_from_messages(session.messages)
        response = answer_from_facts(message, facts)
        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Bonus B3: LLM nhận system + TOÀN BỘ lịch sử thread (không profile, không compact)."""

        session = self._session(user_id, thread_id)
        session.messages.append({"role": "user", "content": message})
        system = SYSTEM_PROMPT + "\n" + LIVE_INSTRUCTIONS
        self.live_usage["calls"] += 1
        mode = "live"
        try:
            result = live_reply(self.langchain_agent, system, session.messages)
            response, prompt_tokens = result["response"], result["prompt_tokens"]
            self.live_usage["input_tokens"] += result["input_tokens"]
            self.live_usage["output_tokens"] += result["output_tokens"]
        except Exception as exc:  # noqa: BLE001 - lỗi provider đa dạng, ghi nhận rồi fallback
            self.live_usage["errors"] += 1
            self.live_usage.setdefault("last_error", type(exc).__name__)
            response = answer_from_facts(message, facts_from_messages(session.messages))
            prompt_tokens = estimate_tokens(SYSTEM_PROMPT) + sum(estimate_tokens(m["content"]) for m in session.messages)
            mode = "offline-fallback"
        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": mode}

    def _maybe_build_langchain_agent(self):
        """Bonus B3: chat model của provider trong config; thread memory vẫn do `sessions` giữ."""

        return build_chat_model(self.config.model)
