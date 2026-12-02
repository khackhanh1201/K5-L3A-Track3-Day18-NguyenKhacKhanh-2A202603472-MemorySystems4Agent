from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    LIVE_INSTRUCTIONS,
    SYSTEM_PROMPT,
    live_reply,
    new_live_usage,
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    combined_confidence,
    estimate_tokens,
    extract_profile_candidates,
    merge_fact,
    summary_facts,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B với ba lớp memory.

    1. within-session: recent messages trong `CompactMemoryManager`
    2. persistent: `User.md` riêng từng user (đọc lại được sau khi tạo instance mới)
    3. compact: phần lịch sử cũ của thread dài được nén thành summary
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_keys: dict[str, list[str]] = {}
        # Bonus B2: TTL decay tính theo lượt (None = tắt). Đọc từ env để không phải đổi LabConfig.
        ttl = os.getenv("MEMORY_DECAY_TTL_TURNS", "").strip()
        self.decay_ttl_turns: int | None = int(ttl) if ttl else None
        self.pinned_fields: set[str] = {"name"}

        # Bonus B3: live mode chỉ bật khi không ép offline và config có provider + credentials.
        self.live_usage = new_live_usage()
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        # Compact state tách theo (user, thread) để hai user cùng tên thread không lẫn lịch sử.
        return f"{user_id}\x1f{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Có live model -> đường live (cùng pipeline memory, LLM sinh câu trả lời); không thì offline."""

        if self.langchain_agent is not None:
            return self._reply(user_id, thread_id, message, live=True)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        # Tính cả metadata bonus (nếu có) để memory growth phản ánh đủ chi phí lưu trữ.
        return self.profile_store.file_size(user_id) + self.profile_store.meta_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(k) for k in self._thread_keys.get(thread_id, []))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Đường offline xác định, đúng thứ tự:

        extraction -> ghi User.md -> append user -> đo prompt -> sinh response -> append assistant -> cộng counter.
        """

        return self._reply(user_id, thread_id, message, live=False)

    def _reply(self, user_id: str, thread_id: str, message: str, live: bool) -> dict[str, Any]:
        key = self._key(user_id, thread_id)
        if key not in self._thread_keys.setdefault(thread_id, []):
            self._thread_keys[thread_id].append(key)

        updates = self._learn(user_id, message)

        self.compact_memory.append(key, "user", message)
        mode = "offline"
        if live:
            response, prompt_tokens, mode = self._live_response(user_id, thread_id, message)
        else:
            prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
            response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", response)

        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "profile_updates": updates,
            "mode": mode,
        }

    def _live_response(self, user_id: str, thread_id: str, message: str) -> tuple[str, int, str]:
        """Gọi LLM với system + User.md + summary + recent (đúng context của lớp memory).

        Lỗi provider (mạng, quota, key sai) không làm hỏng benchmark: rơi về câu trả lời offline,
        đếm vào `live_usage["errors"]` và đánh dấu mode="offline-fallback".
        """

        ctx = self.compact_memory.context(self._key(user_id, thread_id))
        profile = self.profile_store.read_text(user_id).strip()
        system = SYSTEM_PROMPT + "\n" + LIVE_INSTRUCTIONS
        if profile:
            system += "\n\nHồ sơ bền vững (User.md):\n" + profile
        if ctx["summary"]:
            system += "\n\nTóm tắt phần hội thoại cũ:\n" + ctx["summary"]
        self.live_usage["calls"] += 1
        try:
            result = live_reply(self.langchain_agent, system, ctx["messages"])
        except Exception as exc:  # noqa: BLE001 - lỗi provider đa dạng, ghi nhận rồi fallback
            self.live_usage["errors"] += 1
            self.live_usage.setdefault("last_error", type(exc).__name__)
            fallback = self._offline_response(user_id, thread_id, message)
            return fallback, self._estimate_prompt_context_tokens(user_id, thread_id), "offline-fallback"
        self.live_usage["input_tokens"] += result["input_tokens"]
        self.live_usage["output_tokens"] += result["output_tokens"]
        return result["response"], result["prompt_tokens"], "live"

    # ------------------------------------------------------------------
    # Bonus B1 (confidence threshold) + B2 (memory decay)
    # ------------------------------------------------------------------

    def _learn(self, user_id: str, message: str) -> dict[str, str]:
        """Trích fact -> lọc theo confidence -> ghi User.md -> áp dụng decay. Trả về fact đã ghi.

        B1: ứng viên có confidence < `config.confidence_threshold` không ghi ngay mà vào `pending`.
            Nếu cùng giá trị được nhắc lại, confidence gộp theo noisy-OR 1-(1-c)^n; đạt ngưỡng thì ghi.
        B2: mỗi user có đồng hồ logic = số lượt user đã gửi. Fact không được nhắc lại quá
            `decay_ttl_turns × min(số lần nhắc, 3)` lượt bị gỡ khỏi User.md (lưu vào `archived`).
            `name` được ghim, không decay. `decay_ttl_turns=None` (mặc định) = tắt decay.
        """

        threshold = self.config.confidence_threshold
        meta = self.profile_store.read_meta(user_id)
        clock = int(meta.get("clock", 0)) + 1
        pending: dict = meta.get("pending", {})
        seen: dict = meta.get("fields", {})
        archived: dict = meta.get("archived", {})

        accepted: dict[str, str] = {}
        for cand in extract_profile_candidates(message):
            if cand.confidence < threshold:
                key = f"{cand.field}={cand.value}"
                entry = pending.setdefault(key, {"field": cand.field, "value": cand.value,
                                                 "confidence": cand.confidence, "mentions": 0})
                entry["mentions"] += 1
                entry["confidence"] = max(entry["confidence"], cand.confidence)
                entry["combined"] = combined_confidence(entry["confidence"], entry["mentions"])
                entry["last_seen"] = clock
                if entry["combined"] < threshold:
                    continue
                pending.pop(key)
            accepted[cand.field] = merge_fact(cand.field, accepted.get(cand.field, ""), cand.value)

        if accepted:
            self.profile_store.upsert_facts(user_id, accepted)
        for field_name in accepted:
            info = seen.setdefault(field_name, {"mentions": 0})
            info["mentions"] += 1
            info["last_seen"] = clock
            archived.pop(field_name, None)

        if self.decay_ttl_turns is not None:
            for field_name, value in self.profile_store.facts(user_id).items():
                if field_name in self.pinned_fields:
                    continue
                info = seen.setdefault(field_name, {"mentions": 1, "last_seen": clock})
                window = self.decay_ttl_turns * min(int(info["mentions"]), 3)
                if clock - int(info["last_seen"]) > window:
                    self.profile_store.remove_fact(user_id, field_name)
                    archived[field_name] = {"value": value, "last_seen": info["last_seen"], "archived_at": clock}
                    seen.pop(field_name)

        # Chỉ ghi metadata khi tính năng bonus thật sự cần (pending tồn tại hoặc decay bật),
        # để cấu hình mặc định không tạo thêm file ngoài User.md.
        if pending or self.decay_ttl_turns is not None or meta:
            self.profile_store.write_meta(
                user_id, {"clock": clock, "pending": pending, "fields": seen, "archived": archived}
            )
        return accepted

    def archived_fields(self, user_id: str) -> dict:
        return self.profile_store.read_meta(user_id).get("archived", {})

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Context thực sự mang vào lượt: system + User.md + summary + recent (đã gồm user hiện tại)."""

        ctx = self.compact_memory.context(self._key(user_id, thread_id))
        return (
            estimate_tokens(SYSTEM_PROMPT)
            + estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(ctx["summary"])
            + sum(estimate_tokens(m["content"]) for m in ctx["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời từ User.md (nguồn chính, đã cập nhật correction); summary chỉ bù field còn thiếu."""

        facts = dict(summary_facts(self.compact_memory.context(self._key(user_id, thread_id))["summary"]))
        for field_name in self.archived_fields(user_id):  # fact đã decay không được summary hồi sinh
            facts.pop(field_name, None)
        facts.update(self.profile_store.facts(user_id))
        return answer_from_facts(message, facts)

    def _maybe_build_langchain_agent(self):
        """Bonus B3: chat model của provider trong config (openai/anthropic/gemini/ollama/...).

        Memory (User.md, compact, confidence, decay) vẫn do code của bài quản lý để so sánh công bằng
        với offline; LLM chỉ thay bước sinh câu trả lời.
        """

        return build_chat_model(self.config.model)
