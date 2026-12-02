from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from config import DEFAULT_CONFIDENCE_THRESHOLD
from vi_text import find_known_locations, normalize_text, split_sentences

# Bonus B1 — confidence gốc theo độ tường minh của mẫu câu.
CONF_EXPLICIT = 0.9   # "mình tên là", "đang sống ở", "món ăn yêu thích là", "nghề của mình là"
CONF_LIKED = 0.8      # sở thích kỹ thuật suy từ "thích / quan tâm A, B"
CONF_WEAK = 0.75      # đồ uống suy từ danh sách "thích", địa danh ngoài KNOWN_LOCATIONS
HEDGE_FACTOR = 0.5    # câu rào đón / dự định
_HEDGE = re.compile(
    r"hình như|có lẽ|chắc là|chắc mình|không chắc|chưa chắc|đang tính|dự định|định chuyển|"
    r"\bsắp\b|có thể sẽ|nghĩ là mình|biết đâu"
)

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# System prompt ngắn dùng chung cho cả hai agent để phép đo prompt công bằng.
SYSTEM_PROMPT = "Bạn là trợ lý tiếng Việt. Trả lời ngắn gọn, chỉ dùng fact hiện hành của người dùng."

PROFILE_HEADER = "# User.md\n\n## Facts\n"


# ---------------------------------------------------------------------------
# Token estimator (dùng chung cho mọi agent và benchmark)
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ~4 ký tự / token sau khi strip, chuỗi rỗng = 0."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


# ---------------------------------------------------------------------------
# Persistent profile: một User.md cho mỗi user
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
_FACT_LINE = re.compile(r"^- ([a-z_]+): (.*)$", re.MULTILINE)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md` (một file / user dưới `root_dir`)."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        """Ánh xạ user id -> `<root>/<slug>/User.md`.

        - Chỉ chấp nhận ký tự an toàn, không có `..`, `/`, `\\`, `:` => ID không hợp lệ ném ValueError.
        - Windows không phân biệt hoa/thường, nên ID có chữ hoa được thêm hậu tố hash (ký tự `~`
          không thể xuất hiện trong ID hợp lệ) để `Alice` và `alice` không dùng chung file.
        """

        if not isinstance(user_id, str) or not _SAFE_USER_ID.match(user_id) or ".." in user_id:
            raise ValueError(f"Unsafe user id: {user_id!r}")
        slug = user_id
        if user_id != user_id.lower():
            digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:10]
            slug = f"{user_id.lower()}~{digest}"
        root = self.root_dir.resolve()
        path = (root / slug / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Unsafe user id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để không bị chuyển \n -> \r\n trên Windows (file_size khớp nội dung).
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helpers có cấu trúc trên nền markdown ---------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các dòng `- key: value` trong User.md (dòng khác được bỏ qua)."""

        return {key: value.strip() for key, value in _FACT_LINE.findall(self.read_text(user_id))}

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Ghi / cập nhật fact. Fact đơn trị bị thay (correction), fact dạng danh sách được gộp."""

        if not updates:
            return False
        content = self.read_text(user_id)
        if not content:
            content = PROFILE_HEADER
            self.write_text(user_id, content)
        current = self.facts(user_id)
        changed = False
        for key, value in updates.items():
            value = value.strip()
            if not value:
                continue
            new_value = merge_fact(key, current.get(key, ""), value)
            if key in current:
                if current[key] == new_value:
                    continue
                changed |= self.edit_text(user_id, f"- {key}: {current[key]}", f"- {key}: {new_value}")
            else:
                text = self.read_text(user_id)
                if not text.endswith("\n"):
                    text += "\n"
                self.write_text(user_id, text + f"- {key}: {new_value}\n")
                changed = True
            current[key] = new_value
        return changed

    def remove_fact(self, user_id: str, key: str) -> bool:
        """Xoá dòng `- key: value` khỏi User.md (dùng cho memory decay)."""

        value = self.facts(user_id).get(key)
        if value is None:
            return False
        return self.edit_text(user_id, f"- {key}: {value}\n", "") or self.edit_text(
            user_id, f"- {key}: {value}", ""
        )

    # --- metadata cho bonus (confidence pending + decay), file JSON cạnh User.md -----

    def meta_path(self, user_id: str) -> Path:
        return self.path_for(user_id).parent / "memory_meta.json"

    def read_meta(self, user_id: str) -> dict:
        path = self.meta_path(user_id)
        if not path.exists():
            return {}
        return json.loads(path.read_bytes().decode("utf-8"))

    def write_meta(self, user_id: str, meta: dict) -> None:
        path = self.meta_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8"))

    def meta_size(self, user_id: str) -> int:
        path = self.meta_path(user_id)
        return path.stat().st_size if path.exists() else 0


# ---------------------------------------------------------------------------
# Fact extraction (heuristic, offline, xác định)
# ---------------------------------------------------------------------------

_QUESTION_PHRASES = re.compile(
    r"(?:là gì|làm gì|ở đâu|đâu mới là|thế nào|là ai|bao nhiêu|tên gì|con gì|nghề gì|phải không|hay không)"
)
_REQUEST = re.compile(
    r"(?<!mình )(?<!tôi )(?:nhắc lại|tóm tắt|cho mình biết|kể lại|nhớ lại)\s+(?:giúp|cho|hộ|về|ngắn|style|tên|xem)"
)
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s+(?:nhưng|chứ|mà|dù|tuy|song)\s+")

_NEGATION = ("không", "chẳng", "chưa từng", "từng ", "trước đây", "trước đó", "lúc đầu", "ban đầu",
             "nếu", "đừng", "nhắc", " cũ")
_LOCATION_NOISE = ("họp", "công tác", "du lịch", "đùa", "đi chơi", "ghé", "thăm", "ví dụ cũ",
                   "như ví dụ", "quê")
_LOCATION_CUES = {"ở", "sống", "tại", "sang", "về", "đến", "tới", "ra"}
_PROFESSION_CUES = {"làm", "là", "nghề", "sang", "role", "job"}

_EN_TITLE = re.compile(
    r"(?<![\w-])((?:[A-Za-z][A-Za-z0-9+#./-]*\s+){1,2}"
    r"(?:engineer|developer|manager|scientist|analyst|designer|architect|researcher|consultant|"
    r"specialist|tester|administrator|intern|lead))\b",
    re.IGNORECASE,
)
_EN_STOPWORDS = {"sang", "con", "cho", "va", "la", "lam", "mot", "the", "a", "an", "is", "as", "team"}
_VI_TITLES = ("lập trình viên", "kỹ sư phần mềm", "kỹ sư dữ liệu", "kỹ sư", "giáo viên", "giảng viên",
              "bác sĩ", "y tá", "dược sĩ", "sinh viên", "kế toán", "luật sư", "nhà thiết kế",
              "kiến trúc sư", "nhà báo", "nhân viên văn phòng")

_NAME_TRIGGERS = (
    re.compile(r"\b(?:mình|tôi|em|tớ)\s+tên\s+(?:là\s+)?", re.IGNORECASE),
    re.compile(r"\btên\s+(?:của\s+)?(?:mình|tôi|em|tớ)\s+(?:vẫn\s+)?là\s+", re.IGNORECASE),
    re.compile(r"(?:^|[,:;]\s*)tên\s+(?:là\s+)?", re.IGNORECASE),
    re.compile(r"\b(?:gọi|kêu)\s+(?:mình|tôi|em)\s+là\s+", re.IGNORECASE),
)

_TECH_TERMS = re.compile(
    r"(?:\b(?:AI|ML|LLM|RAG|NLP|MLOps|DevOps|SQL|API|GPU)\b|"
    r"(?i:\b(?:python|javascript|typescript|java|golang|rust|kotlin|swift|kubernetes|docker|cloud|"
    r"machine learning|deep learning|data|backend|frontend|react|agent)\b))"
)
_DRINK_TERMS = re.compile(r"(?i:cà phê|cafe|coffee|trà|nước ép|sinh tố|bia|matcha|cacao|sữa)")
_PET_TERMS = re.compile(
    r"(?i:\b(?:chó|mèo|cún|corgi|poodle|husky|shiba|chihuahua|alaska|thỏ|hamster|vẹt|rùa)\b)"
)
_LIKE_VERB = re.compile(
    r"(?i:\b(thích|quan tâm(?:\s+nhiều)?(?:\s+(?:đến|tới|về))?|đam mê|mê)\s+)"
)
_DRINK_FAV = re.compile(
    r"(?i:đồ uống\s+(?:yêu thích|ưa thích|ruột|quen thuộc)(?:\s+của\s+(?:mình|tôi))?\s+(?:vẫn\s+)?là\s+|"
    r"thích uống\s+)([^,.;!?]+)"
)
_FOOD_FAV = re.compile(
    r"(?i:món(?:\s+ăn)?\s+(?:yêu thích|ưa thích|ruột|khoái khẩu)(?:\s+của\s+(?:mình|tôi))?\s+(?:vẫn\s+)?là\s+|"
    r"thích ăn\s+)([^,.;!?]+)"
)
_VALUE_TAIL = re.compile(r"\s+(?:như cũ|nhưng|mỗi ngày|hằng ngày|vì|nhé|nha)\b.*$", re.IGNORECASE)

# Style descriptor: (category, regex, canonical value). Thứ tự = thứ tự hiển thị.
_STYLE_GATE = re.compile(r"trả lời|giải thích|style|trình bày|phong cách")
_STYLE_RULES = (
    ("length", re.compile(r"ngắn|\bgọn\b|lan man"), "ngắn gọn"),
    ("clarity", re.compile(r"rõ ý"), "rõ ý"),
    ("structure", re.compile(r"có cấu trúc"), "có cấu trúc"),
    ("example", re.compile(r"ví dụ thực chiến"), "có ví dụ thực chiến"),
    ("example", re.compile(r"ví dụ thực tế"), "có ví dụ thực tế"),
    ("numbers", re.compile(r"ví dụ số liệu|định lượng"), "có số liệu minh họa"),
    ("tradeoff", re.compile(r"trade-off|đánh đổi"), "nhấn trade-off"),
)
_BULLET_N = re.compile(r"(\d+)\s*bullet")
_BULLET = re.compile(r"bullet|gạch đầu dòng")

LIST_FIELDS = {"interests", "response_style"}


def is_question(sentence: str) -> bool:
    """Câu hỏi / yêu cầu nhắc lại: không phải lời khẳng định nên không được lưu thành fact."""

    s = _norm(sentence).strip()
    if not s:
        return False
    if s.endswith("?"):
        return True
    return bool(_QUESTION_PHRASES.search(s) or _REQUEST.search(s))


def is_query(message: str) -> bool:
    return any(is_question(s) for s in split_sentences(message))


def _clauses(sentence: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT.split(sentence) if c.strip()]


def _negated(prefix_cf: str) -> bool:
    padded = f" {prefix_cf} "
    return any(marker in padded for marker in _NEGATION)


def _capitalized_run(text: str, limit: int = 4) -> str:
    words = []
    for token in text.split():
        word = token.strip(",.;:!?()\"'")
        if not word or not word[0].isupper():
            break
        words.append(word)
        if len(words) >= limit or token[-1] in ",.;:!?)":
            break
    return " ".join(words)


def _extract_name(sentence: str) -> str | None:
    for pattern in _NAME_TRIGGERS:
        for match in pattern.finditer(sentence):
            prefix = _norm(sentence[: match.start()])
            if "không" in prefix.split()[-2:]:
                continue
            name = _capitalized_run(sentence[match.end():])
            if name:
                return name
    return None


def _extract_location(sentence: str) -> tuple[str, float] | None:
    """Trả (địa danh, confidence gốc). Địa danh trong `KNOWN_LOCATIONS` = 0.9, fallback tên riêng = 0.75."""

    found = None
    for clause in _clauses(sentence):
        clause_cf = _norm(clause)
        if any(noise in clause_cf for noise in _LOCATION_NOISE):
            continue
        mentions = find_known_locations(clause)
        clause_n = normalize_text(clause)
        if not mentions:
            # Fallback cho địa danh ngoài danh sách: "sống ở / đang ở / hiện ở <Tên Riêng>".
            match = re.search(r"(?i:\b(?:sống ở|đang ở|hiện ở|chuyển (?:sang|đến|về|ra|vào) sống(?: ở)?)\s+)", clause_n)
            if match:
                candidate = _capitalized_run(clause_n[match.end():], limit=3)
                if candidate and not _negated(_norm(clause_n[: match.start()])):
                    found = (candidate, CONF_WEAK)
            continue
        for location, pos in mentions:
            prefix_cf = _norm(clause_n[:pos])
            words = prefix_cf.split()
            if words and words[-1] == "từ":  # "từ Huế sang Đà Nẵng" -> Huế là nơi cũ
                continue
            if _negated(prefix_cf):
                continue
            if _LOCATION_CUES.intersection(words[-5:]) or "nơi ở" in prefix_cf:
                found = (location, CONF_EXPLICIT)
    return found


def _extract_profession(sentence: str) -> str | None:
    found = None
    for clause in _clauses(sentence):
        clause_n = normalize_text(clause)
        clause_cf = _norm(clause_n)
        if "đùa" in clause_cf:
            continue
        candidates: list[tuple[int, str]] = []
        for match in _EN_TITLE.finditer(clause_n):
            tokens = match.group(1).split()
            while len(tokens) > 1 and tokens[0].lower() in _EN_STOPWORDS:
                tokens = tokens[1:]
            title = " ".join(tokens)
            candidates.append((match.end(1) - len(title), title))
        for title in _VI_TITLES:
            pos = clause_cf.find(title)
            if pos >= 0 and not any(start <= pos < start + len(t) for start, t in candidates):
                candidates.append((pos, clause_n[pos: pos + len(title)]))
        for pos, title in sorted(candidates):
            prefix_cf = _norm(clause_n[:pos])
            words = prefix_cf.split()
            if _negated(prefix_cf) or {"với", "cùng", "cho"}.intersection(words[-3:]):
                continue
            if _cue_directly_before(words, _PROFESSION_CUES):
                found = title
    return found


_PROFESSION_FILLERS = {"vẫn", "đang", "hiện", "hiện tại", "là", "làm", "một", "của", "mình", "tôi", "nghề",
                       "nghiệp", "giờ", "nay", "thì", "chính", "em"}


def _cue_directly_before(words: list[str], cues: set[str]) -> bool:
    """Cue (làm / là / nghề / sang) phải đứng ngay trước chức danh, chỉ cách bởi từ đệm.

    "nghề của mình vẫn là backend engineer" -> đúng; "đây là phần sinh viên học..." -> sai.
    """

    for word in reversed(words[-6:]):
        if word in cues:
            return True
        if word not in _PROFESSION_FILLERS:
            return False
    return False


def _liked_items(sentence: str) -> list[str]:
    match = _LIKE_VERB.search(sentence)
    if not match:
        return []
    prefix = _norm(sentence[: match.start()]).split()
    if prefix[-1:] == ["không"] or prefix[-2:-1] == ["không"]:
        return []
    obj = sentence[match.end():].rstrip(" .!;")
    parts = re.split(r",|\s+và\s+|\s+hoặc\s+", obj)
    return [p.strip() for p in parts if p.strip()]


def _clean_value(value: str) -> str | None:
    value = _VALUE_TAIL.sub("", value).strip(" .,:;")
    if not value or "gì" in _norm(value).split() or len(value.split()) > 6:
        return None
    return value


def _style_descriptors(text: str) -> dict[str, str]:
    cf = _norm(text)
    result: dict[str, str] = {}
    bullet_n = _BULLET_N.search(cf)
    if bullet_n:
        result["format"] = f"{bullet_n.group(1)} bullet"
    elif _BULLET.search(cf):
        result["format"] = "dạng bullet"
    for category, pattern, canonical in _STYLE_RULES:
        if category not in result and pattern.search(cf):
            result[category] = canonical
    return result


def merge_fact(key: str, old: str, new: str) -> str:
    """Fact đơn trị: bản mới thay bản cũ. `interests` gộp danh sách; `response_style` gộp theo nhóm."""

    if not old:
        return new
    if key == "interests":
        items: list[str] = []
        for item in [*old.split(", "), *new.split(", ")]:
            if item and _norm(item) not in {_norm(x) for x in items}:
                items.append(item)
        return ", ".join(items[-8:])
    if key == "response_style":
        merged = _style_descriptors_from_value(old)
        for category, value in _style_descriptors_from_value(new).items():
            if category == "format" and value == "dạng bullet" and merged.get("format", "").endswith(" bullet"):
                continue  # "có bullet" chung chung không xoá "3 bullet" cụ thể
            merged[category] = value
        return "; ".join(merged.values())
    return new


def _style_descriptors_from_value(value: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for part in value.split("; "):
        result.update(_style_descriptors(part))
    return result


@dataclass
class FactCandidate:
    """Một fact ứng viên kèm độ tin cậy (bonus B1)."""

    field: str
    value: str
    confidence: float
    hedged: bool = False


def extract_profile_candidates(message: str) -> list[FactCandidate]:
    """Trích mọi fact ứng viên theo thứ tự câu, kèm confidence (chưa lọc ngưỡng).

    - Bỏ câu hỏi / yêu cầu nhắc lại.
    - Xử lý theo mệnh đề: mệnh đề phủ định ("không còn ở", "trước đó", "từ X sang Y") hoặc nhiễu
      ("nơi đi họp", "câu đùa") không tạo ứng viên.
    - Confidence gốc: mẫu tường minh 0.9; mẫu yếu hơn (đồ uống suy từ "thích A, B", sở thích kỹ thuật,
      địa danh ngoài danh sách) 0.75–0.8. Câu có từ rào đón / dự định ("hình như", "có lẽ", "chắc là",
      "sắp", "dự định"…) nhân 0.5 -> 0.375–0.45, dưới ngưỡng mặc định 0.7.
    """

    candidates: list[FactCandidate] = []
    for sentence in split_sentences(message):
        if is_question(sentence):
            continue
        cf = _norm(sentence)
        hedged = bool(_HEDGE.search(cf))

        def add(field_name: str, value: str, base: float) -> None:
            conf = round(base * (HEDGE_FACTOR if hedged else 1.0), 3)
            candidates.append(FactCandidate(field_name, value, conf, hedged))

        name = _extract_name(sentence)
        if name:
            add("name", name, CONF_EXPLICIT)

        location = _extract_location(sentence)
        if location:
            add("location", *location)

        profession = _extract_profession(sentence)
        if profession:
            add("profession", profession, CONF_EXPLICIT)

        if _STYLE_GATE.search(cf):
            style = _style_descriptors(sentence)
            if style:
                add("response_style", "; ".join(style.values()), CONF_EXPLICIT)

        liked = _liked_items(sentence)
        interests = [item for item in liked if _TECH_TERMS.search(item) and len(item.split()) <= 4]
        if interests:
            add("interests", ", ".join(interests), CONF_LIKED)

        drink_match = _DRINK_FAV.search(sentence)
        drink = _clean_value(drink_match.group(1)) if drink_match else None
        if drink and not _negated(_norm(sentence[: drink_match.start()])):
            add("favorite_drink", drink, CONF_EXPLICIT)
        elif not drink:
            drink = next((_clean_value(i) for i in liked if _DRINK_TERMS.search(i)), None)
            if drink:
                add("favorite_drink", drink, CONF_WEAK)

        food_match = _FOOD_FAV.search(sentence)
        food = _clean_value(food_match.group(1)) if food_match else None
        if food and not _negated(_norm(sentence[: food_match.start()])):
            add("favorite_food", food, CONF_EXPLICIT)

        if re.search(r"\bnuôi\b", cf) and not _negated(cf.split("nuôi")[0]):
            animals = []
            for m in _PET_TERMS.finditer(sentence):
                if m.group(0).lower() not in animals:
                    animals.append(m.group(0).lower())
            if animals:
                pet = " ".join(animals)
                pet_name = re.search(r"\btên\s+(.+)", sentence)
                if pet_name and _capitalized_run(pet_name.group(1), limit=2):
                    pet += f" tên {_capitalized_run(pet_name.group(1), limit=2)}"
                add("pet", pet, CONF_EXPLICIT)
    return candidates


def extract_profile_updates(message: str, threshold: float = DEFAULT_CONFIDENCE_THRESHOLD) -> dict[str, str]:
    """Chuyển lời người dùng thành fact ổn định theo `PROFILE_FIELDS`.

    Chỉ giữ ứng viên có confidence >= `threshold`; đi theo thứ tự câu nên fact khẳng định
    sau cùng thắng (correction). Field danh sách được gộp bằng `merge_fact`.
    """

    updates: dict[str, str] = {}
    for candidate in extract_profile_candidates(message):
        if candidate.confidence >= threshold:
            updates[candidate.field] = merge_fact(candidate.field, updates.get(candidate.field, ""), candidate.value)
    return updates


def combined_confidence(confidence: float, mentions: int) -> float:
    """Noisy-OR: n lần nhắc độc lập với cùng độ tin cậy c -> 1 - (1 - c)^n."""

    return round(1 - (1 - confidence) ** max(1, mentions), 3)


def facts_from_messages(messages: list[dict[str, str]]) -> dict[str, str]:
    """Gộp fact từ các tin nhắn user theo thứ tự (dùng cho memory trong một thread)."""

    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "user":
            continue
        for key, value in extract_profile_updates(message.get("content", "")).items():
            facts[key] = merge_fact(key, facts.get(key, ""), value)
    return facts


# ---------------------------------------------------------------------------
# Trả lời offline dựa trên fact (dùng chung để hai agent chỉ khác nhau ở phạm vi nhớ)
# ---------------------------------------------------------------------------

_FIELD_TRIGGERS = {
    "name": re.compile(r"\btên\b|là ai"),
    "location": re.compile(r"\bở\b|nơi ở|\bsống\b"),
    "profession": re.compile(r"nghề|làm gì|công việc"),
    "response_style": re.compile(r"style|kiểu trả lời|phong cách|cách trả lời"),
    "interests": re.compile(r"quan tâm|sở thích"),
    "favorite_drink": re.compile(r"đồ uống|uống gì|thức uống"),
    "favorite_food": re.compile(r"món ăn|ăn gì|\bmón\b"),
    "pet": re.compile(r"\bnuôi\b|thú cưng|con gì"),
}
_PROFILE_SUMMARY = re.compile(r"tóm tắt|về mình|mình là ai|là ai")


def requested_fields(message: str) -> list[str]:
    cf = _norm(message)
    fields = [key for key, pattern in _FIELD_TRIGGERS.items() if pattern.search(cf)]
    if _PROFILE_SUMMARY.search(cf):
        for key in ("name", "profession", "interests"):
            if key not in fields:
                fields.append(key)
    return [key for key in PROFILE_FIELDS if key in fields]


def answer_from_facts(message: str, facts: dict[str, str]) -> str:
    """Câu trả lời xác định: chỉ nêu fact hiện hành, không lặp lại giá trị cũ từ câu hỏi."""

    if not is_query(message):
        return "Đã ghi nhận."
    fields = requested_fields(message)
    if not fields:
        return "Mình chưa rõ bạn muốn hỏi thông tin nào."
    lines = [f"- {PROFILE_FIELDS[key]}: {facts.get(key) or 'chưa có thông tin'}" for key in fields]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Live mode (bonus B3): gọi chat model LangChain với đúng context mà agent mang theo
# ---------------------------------------------------------------------------

LIVE_INSTRUCTIONS = (
    "Trả lời bằng tiếng Việt, tối đa 3 câu ngắn. Nếu người dùng chỉ kể thông tin, xác nhận ngắn gọn. "
    "Khi được hỏi về bản thân người dùng, chỉ dùng fact hiện hành trong hồ sơ hoặc hội thoại; "
    "không nhắc lại giá trị cũ đã bị đính chính; nếu không có thông tin thì nói chưa biết."
)


def live_reply(model, system_text: str, messages: list[dict[str, str]]) -> dict:
    """Gửi system + messages tới chat model, trả về text, prompt ước lượng và usage provider báo.

    Dùng tuple ("system"/"human"/"ai", text) để không phụ thuộc trực tiếp vào langchain_core
    (model LangChain nào cũng nhận dạng này; test dùng model giả có cùng `invoke`).
    """

    from model_provider import message_text

    payload = [("system", system_text)] + [
        ("human" if m["role"] == "user" else "ai", m["content"]) for m in messages
    ]
    result = model.invoke(payload)
    usage = getattr(result, "usage_metadata", None) or {}
    return {
        "response": message_text(result).strip(),
        "prompt_tokens": sum(estimate_tokens(text) for _, text in payload),
        "input_tokens": int(usage.get("input_tokens", 0) or 0),
        "output_tokens": int(usage.get("output_tokens", 0) or 0),
    }


def new_live_usage() -> dict[str, int]:
    return {"calls": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0}


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

_GIST_WORDS = 10


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for line in summary.splitlines():
        if line.startswith("Facts: "):
            for part in line[len("Facts: "):].split(" | "):
                if "=" in part:
                    key, value = part.split("=", 1)
                    facts[key.strip()] = value.strip()
        elif line.startswith("- "):
            notes.append(line[2:])
    return facts, notes


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic phần lịch sử cũ.

    - Message role `summary` (summary trước đó) được phân tích lại để KẾ THỪA fact và ghi chú cũ.
    - Fact ổn định từ tin nhắn user được giữ đầy đủ ở dòng `Facts:` (correction: bản sau thắng).
    - Mỗi tin nhắn user còn lại một gist ~10 từ; chỉ giữ `max_items` gist mới nhất để summary không phình.
    """

    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        role, content = message.get("role", ""), message.get("content", "")
        if role == "summary":
            old_facts, old_notes = _parse_summary(content)
            for key, value in old_facts.items():
                facts[key] = merge_fact(key, facts.get(key, ""), value)
            notes.extend(old_notes)
            continue
        if role != "user":
            continue
        for key, value in extract_profile_updates(content).items():
            facts[key] = merge_fact(key, facts.get(key, ""), value)
        words = normalize_text(content).split()
        if words:
            notes.append(" ".join(words[:_GIST_WORDS]) + (" …" if len(words) > _GIST_WORDS else ""))
    lines = []
    if facts:
        lines.append("Facts: " + " | ".join(f"{k}={v}" for k, v in facts.items()))
    kept = notes[-max_items:] if max_items > 0 else []
    if kept:
        lines.append("Earlier topics:")
        lines.extend(f"- {note}" for note in kept)
    return "\n".join(lines)


def summary_facts(summary: str) -> dict[str, str]:
    return _parse_summary(summary)[0]


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài: giữ nguyên recent messages, nén phần cũ vào summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def context_tokens(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        return estimate_tokens(thread["summary"]) + sum(
            estimate_tokens(m["content"]) for m in thread["messages"]
        )

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]
        messages.append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if self.context_tokens(thread_id) <= self.threshold_tokens or len(messages) <= keep:
            return
        old = messages[: len(messages) - keep]
        recent = messages[len(messages) - keep:]
        previous = [{"role": "summary", "content": thread["summary"]}] if thread["summary"] else []
        thread["summary"] = summarize_messages(previous + old)
        thread["messages"] = recent
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id) or {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
