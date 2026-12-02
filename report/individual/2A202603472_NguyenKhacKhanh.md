# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Khắc Khánh
- MSSV: 2A202603472
- Link repo và commit code đã chạy: https://github.com/khackhanh1201/K5-L3A-Track3-Day18-NguyenKhacKhanh-2A202603472-MemorySystems4Agent — commit `ecc4be1` (base của đề: `fab9df1`); mọi log trong `lab/results/` sinh từ code của commit này
- Môi trường: Windows 11, Python 3.12.3, venv chỉ cài `lab/config/requirements.txt` (pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0). Core không dùng API key / mạng; riêng B3 dùng venv `.venv/live` và key Gemini trong `.env` (không commit).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py                 # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q   # 27 passed
python lab/tools/test_lab.py lab/tests/student -q      # 17 passed (4 bắt buộc + 6 B1/B2 + 7 B3)
python lab/src/benchmark.py
python lab/src/benchmark.py --bonus              # bảng đối chứng B1/B2
python lab/tools/test_lab.py -q                  # 64 passed
# B3 (tuỳ chọn, cần API key, venv riêng):
python -m venv .venv\live; .venv\live\Scripts\python -m pip install -r lab/config/requirements-live.txt
.venv\live\Scripts\python lab/src/benchmark.py --live
```

## Thiết kế CP1–CP3

**Ba lớp memory tách biệt** (`lab/src/memory_store.py`, `agent_advanced.py`):

| Lớp | Nơi lưu | Vòng đời | Dùng để |
|---|---|---|---|
| Short-term (recent) | `CompactMemoryManager.state[user␟thread]["messages"]` | RAM, theo thread | follow-up trong cùng thread, giữ nguyên văn `keep_messages` tin gần nhất |
| Compact summary | `state[...]["summary"]` | RAM, theo thread | thay phần lịch sử cũ khi context vượt `threshold_tokens` |
| Persistent profile | `state/profiles/<user>/User.md` | Đĩa, theo user | fact ổn định đọc lại được sau khi tạo instance mới, ở thread mới |

**Estimator** — `estimate_tokens`: `ceil(len(text.strip()) / 4)`, chuỗi rỗng/chỉ khoảng trắng = 0. Dùng chung cho cả hai agent, compact manager và benchmark.

**Định dạng `User.md`** — markdown, một fact/dòng dạng `- key: value` theo `PROFILE_FIELDS`, ví dụ (hồ sơ thật cuối suite Standard):

```markdown
# User.md

## Facts
- name: DũngCT
- location: Huế
- profession: MLOps engineer
- interests: Python, AI ứng dụng, AI agent
- favorite_drink: cà phê sữa đá
- response_style: ngắn gọn; rõ ý; có ví dụ thực chiến; dạng bullet; nhấn trade-off; có cấu trúc
- favorite_food: mì Quảng
- pet: corgi tên Bơ
```

`UserProfileStore.upsert_facts` cập nhật bằng `edit_text` (thay đúng dòng `- key: old`) nên correction **thay** fact cũ thay vì thêm dòng — file không phình vô hạn. Field đơn trị (tên, nơi ở, nghề…) bản mới thắng; `interests` gộp danh sách (tối đa 8); `response_style` gộp theo nhóm (độ dài / định dạng bullet / ví dụ / trade-off…), trong đó "có bullet" chung chung không xoá "3 bullet" cụ thể (`merge_fact`).

**Trích fact + correction + nhiễu** — `extract_profile_updates`:
1. Tách câu (`split_sentences`), **bỏ câu hỏi/yêu cầu** (`is_question`: kết thúc `?`, chứa cụm hỏi như "là gì", "ở đâu", "thế nào", hoặc yêu cầu "nhắc lại giúp mình…", "tóm tắt…"). Vì vậy "Mình có sống ở Đà Nẵng không?" không ghi gì.
2. Nơi ở/nghề xử lý **theo mệnh đề** (tách theo `, ; :` và "nhưng / chứ / mà / dù"). Một địa danh (từ `find_known_locations`) chỉ được nhận khi trong ≤5 từ đứng trước có cue cư trú (`ở, sống, tại, sang, về, ra…`) hoặc "nơi ở", và mệnh đề **không** có dấu hiệu phủ định/quá khứ (`không, không còn, trước đó, lúc đầu, nếu, đừng, nhắc…`) hay nhiễu (`họp, công tác, du lịch, đùa, quê, như ví dụ cũ…`). "từ X sang Y" → X là nơi cũ.
   - "giờ mình đang ở Huế **chứ** không còn ở Đà Nẵng" → Huế; "Hà Nội chỉ là nơi đi **họp**" → bỏ qua.
3. Nghề: chức danh tiếng Anh (`… engineer/manager/scientist…`) hoặc danh sách tiếng Việt; chỉ nhận khi **cue (`làm, là, nghề, sang`) đứng ngay trước**, chỉ cách bởi từ đệm (`vẫn, đang, một, của mình…`). Mệnh đề có "đùa" bị bỏ ("Product manager chỉ là câu đùa").
4. Tên (`mình tên là …`, `tên mình là …`, `: tên X`), đồ uống/món ăn yêu thích, thú cưng (`nuôi … corgi tên Bơ`), mối quan tâm kỹ thuật (đối tượng sau "thích/quan tâm" có từ khoá kỹ thuật; `AI` so khớp phân biệt hoa/thường để không nhầm với "ai" = "người nào").
5. Đi theo thứ tự câu ⇒ fact khẳng định sau cùng thắng.

Agent **không đọc `expected_contains`**; các quy tắc là cue ngôn ngữ chung, đã thử với tên/thành phố/nghề ngoài dataset (Thu Hà, Cần Thơ → Quy Nhơn, data engineer, Vũng Tàu là nơi công tác, data scientist là câu đùa) trong test cá nhân.

**Compact** — `CompactMemoryManager.append`: sau khi thêm message, nếu `estimate(summary) + Σ estimate(messages) > threshold_tokens` và còn nhiều hơn `keep_messages` tin, phần cũ `messages[:-keep]` được nén bằng `summarize_messages([summary cũ] + phần cũ)`, recent giữ nguyên văn, `compactions += 1` (chỉ tăng khi thật sự có phần cũ bị nén). `summarize_messages` phân tích lại summary trước (kế thừa), gom fact ổn định vào dòng `Facts:` và giữ tối đa 6 gist ~10 từ — summary có kích thước gần như cố định. Summary thật cuối stress test:

```text
Facts: name=DũngCT Stress | location=Đà Nẵng | profession=MLOps engineer | response_style=3 bullet; ngắn gọn; nhấn trade-off; có ví dụ thực chiến; có cấu trúc | interests=Python, AI ứng dụng, MLOps
Earlier topics:
- Mình thêm một correction nhỏ để xem advanced agent có …
- … (6 gist)
```

**Tách user/thread** — cả hai agent khoá state theo `user␟thread` (ký tự phân cách `\x1f`), nên hai user dùng chung tên thread không thấy lịch sử của nhau; counter đọc theo `thread_id` theo đúng interface.

**Bảo vệ đường dẫn** — `UserProfileStore.path_for`: chỉ chấp nhận `[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}` và không chứa `..`, ngược lại ném `ValueError` (`../../outside`, `..\outside`, `C:/outside`). Kiểm tra thêm `resolve().is_relative_to(root)`. Vì Windows không phân biệt hoa/thường, ID có chữ hoa được thêm hậu tố `~<sha256[:10]>` (ký tự `~` không thể có trong ID hợp lệ) để `Alice` và `alice` không dùng chung file. File ghi bằng bytes UTF-8 để `file_size` = số byte nội dung trên mọi OS.

**Luồng Advanced** (`AdvancedAgent._reply_offline`): extraction → `upsert_facts` vào `User.md` → append user → đo prompt (system + `User.md` + summary + recent, message hiện tại tính đúng một lần vì đã nằm trong recent) → sinh response từ `User.md` (summary chỉ bù field còn thiếu) → append assistant → cộng counter. **Baseline** chỉ trích fact từ lịch sử của chính thread đó, không tạo file, prompt = system + toàn bộ lịch sử thread. Hai agent dùng chung `answer_from_facts`, nên khác biệt trong benchmark đến từ **phạm vi memory**, không phải từ cách viết câu trả lời. Câu trả lời chỉ liệt kê fact hiện hành của field được hỏi, không lặp lại giá trị cũ có trong câu hỏi.

## Hai bảng benchmark CP4

Log đầy đủ: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Config mặc định: `compact_threshold_tokens=600`, `compact_keep_messages=4`.

**Standard (10 conversation, 101 lượt, 14 câu recall)**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2351 | 12573 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2342 | 20145 | 1.000 | 5.00 | 337 | 0 |

**Long-Context Stress (1 conversation, 16 lượt, 3 câu recall)**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2535 | 21520 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2551 | 8501 | 1.000 | 5.00 | 245 | 7 |

**Công thức quality (0–5)** — `heuristic_quality`:
`quality = 3 × coverage + 1 × [không chứa "chưa có thông tin"/"không biết"/"chưa rõ"] + 1 × [1 ≤ estimate_tokens(answer) ≤ 80]`, `coverage = số chuỗi kỳ vọng xuất hiện / tổng`, response rỗng = 0. Đây là heuristic so khớp chuỗi + độ dài, **không** phải đánh giá ngữ nghĩa của một LLM thật. Baseline được 1.00 vì câu trả lời ngắn (+1) nhưng không có fact và nói "chưa có thông tin".

**Recall** — chuẩn hoá Unicode NFC + `casefold()` cho cả answer và expected; đủ tất cả = 1, một phần = 0.5, không có = 0, expected rỗng = 0. Trung bình trên mọi câu recall của suite.

**Phạm vi đếm** — *Agent tokens only* = Σ estimate(user) + estimate(assistant) của mọi lượt (training + recall), không cộng lịch sử lặp lại. *Prompt tokens processed* = Σ context thật sự dùng mỗi lượt (system + profile + summary + recent/lịch sử + user hiện tại một lần). *Compactions* cộng trên mọi training và recall thread. *Memory growth* = Σ size(User.md) sau − trước, trên mọi user của suite (Baseline = 0).

**State sạch / lặp lại** — `run_suite` tạo `tempfile.TemporaryDirectory()` mới và `dataclasses.replace(config, state_dir=tmp)` cho **từng agent của từng suite**; thư mục tự xoá khi xong, không đụng `state/` thật. Mỗi câu recall dùng một thread mới (`<agent>:<idx>:<conv>:recall:<i>`), hỏi ngay sau conversation tương ứng; hồ sơ được giữ qua các conversation trong cùng suite. Chạy `benchmark.py` hai lần: `diff` hai output **giống hệt nhau**.

## Phân tích và test CP5

**Recall qua instance mới.** Advanced đạt 1.0 ở cả hai suite vì mọi câu recall chạy ở thread mới — chỗ duy nhất còn fact là `User.md` trên đĩa. Baseline đạt 0 đúng như thiết kế: thread mới không có lịch sử. Test autograder `test_advanced_recalls_after_instance_restart` và test cá nhân đều tạo **instance mới** từ cùng `state_dir` trước khi hỏi, nên không thể pass nhờ dict trên RAM.

**Vì sao Advanced tốn hơn ở hội thoại ngắn.** Ở Standard, Advanced xử lý **20145** prompt token so với **12573** của Baseline (+60%). Các conversation ngắn (≈10 lượt, mỗi lượt ~15–30 token) không bao giờ chạm ngưỡng 600 nên không có compaction nào; trong khi đó `User.md` (~80–100 token khi đầy) được nạp vào **mọi** lượt, kể cả 115 lượt (101 training + 14 recall). Đây là chi phí cố định của persistent memory: đổi token lấy recall 0 → 1.

**Compact thay đổi prompt load ở thread dài.** Ở Stress (16 lượt rất dài, ~150–250 token/lượt), Baseline gửi lại toàn bộ lịch sử nên prompt tăng gần bậc hai: **21520**. Advanced compact 7 lần, mỗi lượt chỉ mang profile + summary (~150 token, gần cố định) + 4 tin recent: **8501** (−60.5%). Hai cột *Agent tokens only* gần như bằng nhau (2535 vs 2551) vì phần hội thoại user/assistant là như nhau — sự khác biệt nằm hoàn toàn ở lượng context lặp lại. Đó là lý do phải tách hai chỉ số: token hội thoại không phản ánh chi phí xử lý thật.

**Memory growth.** 337 byte (Standard, 8 field) và 245 byte (Stress, 5 field). Vì correction là *edit tại chỗ* nên 5 lần đính chính/lặp lại nơi ở/nghề không làm file dài thêm; chỉ field mới mới thêm dòng. Rủi ro còn lại: `interests` và `response_style` là danh sách gộp — đã chặn (≤8 mục, mỗi nhóm style một giá trị) nhưng không có cơ chế decay.

**Fact sai / summary mất thông tin / giới hạn so khớp chuỗi.**
- Extraction là heuristic theo cue: câu nói vòng ("dạo này mình hay ngủ lại ở nhà bạn ở Hà Nội"), địa danh ngoài `KNOWN_LOCATIONS` không theo mẫu "sống ở / đang ở X", hoặc phủ định đặt xa có thể bị hiểu sai. Một fact sai một khi đã vào `User.md` sẽ được nạp vào mọi phiên sau cho đến khi bị correction.
- Summary chỉ giữ fact theo schema + 6 gist ~10 từ. Nội dung không thuộc schema (ví dụ pattern "readiness / externality / uncertainty / efficiency" trong stress test) chỉ còn dưới dạng gist bị cắt — nghĩa là "nhớ" ở mức chủ đề, không còn lập luận chi tiết.
- Recall so khớp chuỗi: một câu trả lời liệt kê cả nơi cũ lẫn nơi mới vẫn được điểm. Vì vậy test correction (autograder và test cá nhân) kiểm tra thêm các giá trị **không được** xuất hiện (Đà Nẵng, Hà Nội, product manager; Cần Thơ, Vũng Tàu, data scientist).
- Token là ước lượng `len/4`, không phải tokenizer hay hoá đơn API thật; tiếng Việt có dấu thường tốn token hơn ước lượng này.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`; log [`pytest-student.txt`](../../lab/results/pytest-student.txt) gồm 17 passed = 4 test này + 6 test B1/B2 trong `test_bonus.py` + 7 test B3 trong `test_live.py`):
1. `test_user_markdown_read_write_edit` — đọc user chưa có file = `""`, write/read, `edit_text` chỉ thay lần đầu, chuỗi không có → `False` và nội dung giữ nguyên, user khác không bị ảnh hưởng, instance mới đọc lại được, `file_size` = byte UTF-8, `upsert_facts` thay fact (correction), ID không an toàn → `ValueError`, `Alice` ≠ `alice`.
2. `test_compact_trigger` — recent giữ đúng nội dung/thứ tự/role, compact ≥ 2 lần nhưng tên + thành phố ở message đầu tiên vẫn trong summary, summary ngắn hơn một nửa phần lịch sử bị thay, thread khác có counter riêng.
3. `test_cross_session_recall` — dữ liệu **ngoài dataset**: tên Thu Hà, Cần Thơ → Quy Nhơn (correction), Vũng Tàu là nơi công tác (nhiễu), "data scientist chỉ là câu đùa", câu hỏi chứa địa danh cũ, thêm user thứ hai. Instance Advanced mới ở thread mới phải trả lời Thu Hà / Quy Nhơn / data engineer và **không** chứa Cần Thơ, Vũng Tàu, data scientist hay dữ liệu của user kia. Baseline nhớ trong thread cũ, quên ở thread mới, không tạo file.
4. `test_compact_reduces_prompt_load_on_long_thread` — 31 lượt dài: Advanced có compaction, prompt < ½ Baseline, và vẫn trả lời được tên đã nói ở lượt đầu trong cùng thread.

**Kiểm tra test có bắt lỗi (mutation)** — tạm sửa code thành 3 biến thể sai rồi chạy test cá nhân, sau đó khôi phục: (a) compact bỏ summary cũ → `test_compact_trigger` fail; (b) Baseline khoá session theo user thay vì thread → `test_cross_session_recall` fail; (c) Advanced không đọc `User.md` khi trả lời → `test_cross_session_recall` fail.

**Lỗi đã tìm được và cách sửa.** Khi chạy thử extraction trên toàn bộ turn của dataset, tôi in ra từng fact được trích và phát hiện hai lỗi:
1. "giờ chuyển sang MLOps engineer" bị nhận **location = "MLOps"** vì luật fallback cho địa danh ngoài danh sách chấp nhận "chuyển sang + Từ Viết Hoa". Sửa: fallback chỉ nhận "chuyển sang/đến/về **sống** (ở)", "sống ở", "đang ở", "hiện ở".
2. "Mình nghĩ đây là phần sinh viên học được nhiều nhất" bị nhận **profession = "sinh viên"** (cue "là" nằm trong 6 từ trước), ghi đè MLOps engineer. Sửa: thêm `_cue_directly_before` — cue phải đứng ngay trước chức danh, chỉ cách bởi từ đệm.
Kiểm lại: chạy lại script in fact — hồ sơ cuối là `profession: MLOps engineer`, không còn `location: MLOps`; toàn bộ test pass ([`pytest-core.txt`](../../lab/results/pytest-core.txt): 27 passed).

## Bonus và tự đánh giá

Đã làm cả **B1**, **B2** (chạy offline, kết quả xác định) và **B3** (live mode với Gemini, xem mục B3 bên dưới). Log đối chứng B1/B2: [`lab/results/bonus.txt`](../../lab/results/bonus.txt) (`python lab/src/benchmark.py --bonus`, chạy 2 lần cho output giống nhau). Test: `lab/tests/student/test_bonus.py` (6 test).

Bảng benchmark bắt buộc ở trên **không đổi** sau khi thêm bonus: decay mặc định tắt, và không có câu nào trong dataset bị chặn bởi ngưỡng confidence (đã `diff` với log cũ).

### B1 — Confidence threshold (+3)

**Thiết kế** (`extract_profile_candidates`, `AdvancedAgent._learn`):
- Mỗi fact ứng viên có confidence gốc dựa trên độ tường minh của mẫu câu: mẫu tường minh ("mình tên là", "đang sống ở", "món ăn yêu thích là", "nghề của mình là") = 0.9; sở thích kỹ thuật suy từ "thích A, B" = 0.8; đồ uống suy từ danh sách "thích" hoặc địa danh ngoài `KNOWN_LOCATIONS` = 0.75.
- Câu có từ rào đón hoặc nói về dự định ("hình như", "có lẽ", "chắc là", "chưa chắc", "sắp", "dự định", "có thể sẽ"…) bị nhân 0.5, nên còn 0.375–0.45.
- Chỉ ghi vào `User.md` khi `confidence >= config.confidence_threshold` (mặc định 0.7, có thể đổi bằng `PROFILE_CONFIDENCE_THRESHOLD`). Ứng viên dưới ngưỡng vào `pending` trong `memory_meta.json` (đặt cạnh `User.md`, không đưa vào prompt).
- Nếu cùng một giá trị được nhắc lại, confidence gộp theo noisy-OR `1 − (1 − c)^n`. Với c = 0.45: lần 2 được 0.6975 (vẫn pending), lần 3 được 0.834 thì mới ghi.
- Câu khẳng định tường minh vẫn được ghi ngay, nên ngưỡng không chặn correction thật.

**Đối chứng trước/sau** (kịch bản ngoài dataset, mỗi checkpoint hỏi ở một thread mới):

| Threshold | Checkpoint đúng | Câu rào đón ghi ngay vào User.md | Update thật được ghi |
|---:|---:|---:|---:|
| 0.0 (trước: ghi mọi ứng viên) | 3/7 | 3 | có |
| 0.7 (sau) | 7/7 | 0 | có |

Với threshold 0.0, câu "Hình như tháng sau mình sẽ chuyển ra Hà Nội, nhưng chưa chắc" ghi đè Huế; "Có lẽ mình sẽ chuyển sang làm product manager" ghi đè data engineer; "Chắc là mình thích uống trà sữa" ghi ngay từ lần đầu. Với 0.7 cả ba đều bị giữ ở pending. Câu "Giờ mình đã chuyển ra sống ở Hà Nội rồi" (tường minh) vẫn cập nhật nơi ở ở cả hai mức. Trên dataset, recall Standard/Stress là 1.000/1.000 ở cả hai mức, tức là không hồi quy.

**Rủi ro:** danh sách từ rào đón là heuristic. Người dùng nói chắc chắn nhưng lỡ dùng "chắc là" thì fact bị trễ (phải nhắc 3 lần); câu rào đón không nằm trong danh sách vẫn lọt qua. Hằng số 0.9/0.5 là chọn tay, chưa được hiệu chỉnh bằng dữ liệu.

### B2 — Memory decay có kiểm soát (+3)

**Thiết kế** (`AdvancedAgent._learn`):
- Mỗi user có một đồng hồ logic bằng số lượt user đã gửi, lưu trong `memory_meta.json`. Dùng lượt thay vì giờ thật nên test hoàn toàn xác định.
- Mỗi field lưu `last_seen` và `mentions`. Cửa sổ giữ = `TTL × min(mentions, 3)`, nên fact được nhắc nhiều thì sống lâu hơn (tần suất).
- Khi `clock − last_seen > cửa sổ`, fact bị gỡ khỏi `User.md` và chuyển vào `archived`. Fact đã decay cũng không được summary của thread hồi sinh. Nhắc lại fact đó thì nó được ghi lại và rời `archived`.
- `name` được ghim, không bao giờ decay.
- Decay mặc định tắt (`MEMORY_DECAY_TTL_TURNS` để trống, hoặc gán `agent.decay_ttl_turns`).

**Đối chứng trên Standard** (Advanced, cùng giao thức CP4):

| TTL (lượt) | Recall | Prompt tokens processed | Memory growth (bytes) | Field bị decay cuối suite |
|---|---:|---:|---:|---|
| tắt | 1.000 | 20145 | 337 | — |
| 60 | 0.964 | 19939 | 892 | favorite_food, pet |
| 30 | 0.821 | 18437 | 883 | favorite_drink, favorite_food, pet |
| 15 | 0.786 | 17332 | 904 | favorite_drink, favorite_food, interests, location, pet, profession |

**Tác động tới recall và nguy cơ quên fact còn đúng:** decay giảm prompt (−1% đến −14%) nhưng làm recall tụt (1.000 xuống 0.786). Các fact bị quên **vẫn còn đúng**: mì Quảng và corgi Bơ chỉ được nói một lần ở conv-04, rồi được hỏi lại ở conv-08 và conv-10. Lý do là chúng ổn định nhưng hiếm khi được nhắc lại, mà "lâu không nhắc" không có nghĩa là "đã sai". Vì vậy decay chỉ phù hợp với fact dễ thay đổi; fact định danh nên được ghim. Một biến thể an toàn hơn là hỏi lại người dùng trước khi quên, thay vì xoá. Memory growth ở các dòng có decay cao hơn vì tính cả `memory_meta.json` (đồng hồ, `last_seen`, `archived`); đó là chi phí lưu trữ thật của cơ chế này.

**Test** (`test_bonus.py`): điểm confidence tường minh/rào đón và noisy-OR; threshold 0.0 so với 0.7 trên cùng input; nhắc lại lần 3 mới được ghi; decay tắt thì giữ fact và không tạo file phụ; TTL=3 thì lượt thứ 4 chưa decay, lượt thứ 5 decay, `name` được ghim, summary không hồi sinh fact; tần suất kéo dài cửa sổ và nhắc lại thì hồi sinh. Mutation: bỏ ngưỡng, cho summary hồi sinh fact, bỏ yếu tố tần suất, bỏ ghim `name` — cả 4 biến thể đều làm test fail.

### B3 — Live mode (+4)

**Thiết kế** (`live_reply` trong `memory_store.py`; `_reply_live` / `_live_response` trong hai agent; `live_main` trong `benchmark.py`):
- Model được tạo bằng `build_chat_model(config.model)`, nên provider và model lấy từ `.env` (`LLM_PROVIDER`, `LLM_MODEL`, key). Live chỉ bật khi `config.live_mode` (có provider, có credentials, `LAB_FORCE_OFFLINE≠1`) **và** `force_offline=False`. Core test và benchmark chuẩn luôn ép offline nên người chấm không cần API key.
- Pipeline memory giữ nguyên: extraction, B1, B2, `User.md`, compact. LLM chỉ thay bước sinh câu trả lời. Context gửi đi: **Baseline** là system + toàn bộ lịch sử thread; **Advanced** là system + `User.md` + summary + recent. Nhờ vậy so sánh offline/live là so sánh trên đúng cùng phạm vi memory.
- *Prompt tokens processed* ở live được ước lượng `ceil(len/4)` trên **đúng nội dung gửi đi**, nên so được với offline; số token provider báo (`usage_metadata`) được in riêng.
- Lỗi provider (mạng, quota, key sai) không làm hỏng run: câu trả lời đó rơi về offline, được đếm vào cột *Errors* và đánh dấu `mode="offline-fallback"`. Trước khi chạy có một lời gọi preflight; key sai hoặc model không tồn tại thì dừng ngay, không sinh log giả.
- Secret: key chỉ nằm trong `.env` (đã bị `.gitignore` bỏ qua). Log chỉ in provider/model. Sau khi chạy tôi đã grep log để chắc giá trị key không xuất hiện. Dependency live được cài trong một venv riêng `.venv/live`, tách khỏi venv core.

**Quá trình chạy (trung thực):** lần đầu dùng OpenAI `gpt-4o-mini`, nhưng key bị từ chối (401 `invalid_api_key`) ở cả 268 lượt gọi. Kết quả đó toàn là fallback offline nên đã bị xoá, và tôi thêm preflight để không lặp lại. Sau đó chuyển sang Google AI Studio: `gemini-2.5-flash` báo 404 (không còn mở cho người dùng mới), `gemini-3.5-flash` báo 503 (quá tải), `gemini-3.5-flash-lite` chạy được và là model dùng cho log.

**Kết quả** — [`lab/results/live.txt`](../../lab/results/live.txt), provider `gemini`, model `gemini-3.5-flash-lite` (model này bỏ qua tham số temperature):

| Suite | Agent | Agent tokens | Prompt tokens | Recall | Quality | Compactions | Provider in/out tokens | Errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | Baseline offline | 2351 | 12573 | 0.000 | 1.00 | 0 | — | — |
| Standard | Advanced offline | 2342 | 20145 | 1.000 | 5.00 | 0 | — | — |
| Standard | Baseline live | 4305 | 28122 | 0.179 | 2.14 | 0 | 29274 / 2702 | 2/115 |
| Standard | Advanced live | 5242 | 40176 | 0.964 | 4.95 | 1 | 43994 / 3950 | 4/115 |
| Stress | Baseline offline | 2535 | 21520 | 0.000 | 1.00 | 0 | — | — |
| Stress | Advanced offline | 2551 | 8501 | 1.000 | 5.00 | 7 | — | — |
| Stress | Baseline live | 3602 | 30225 | 0.000 | 1.33 | 0 | 33058 / 1489 | 0/19 |
| Stress | Advanced live | 4299 | 12092 | 1.000 | 5.00 | 28 | 13225 / 2102 | 0/19 |

**So sánh offline / live:**
- **Kết luận chính không đổi.** Với LLM thật, Advanced vẫn recall 0.96–1.0 còn Baseline ≈ 0. Ở thread dài, Advanced vẫn tốn ít prompt hơn rõ rệt: provider báo 13 225 input token, so với 33 058 của Baseline (−60%), khớp với ước lượng offline (−60.5%). Điều này cho thấy estimator `len/4` sai lệch về giá trị tuyệt đối nhưng giữ đúng tỉ lệ so sánh.
- **Câu trả lời LLM dài hơn khoảng 2 lần** (agent tokens 4–5k so với 2.3–2.5k). Lịch sử vì thế phình nhanh hơn: Advanced compact 28 lần ở Stress (offline chỉ 7) và 1 lần ở Standard. Ở Standard, prompt live của cả hai agent đều tăng gấp đôi so với offline.
- **Baseline live có recall 0.179 dù không có memory qua thread.** Khả năng cao đây là điểm "ảo" của phép so khớp chuỗi: câu hỏi recall đã chứa "DũngCT" và LLM lặp lại tên đó trong câu trả lời, nên được 0.5 cho câu đó. Tôi chưa kiểm tra từng câu trả lời. Đây là minh hoạ cụ thể cho giới hạn của recall dạng so khớp chuỗi đã nêu ở trên.
- **Advanced live mất 0.036 recall** (một câu chỉ được 0.5). Lý do có thể là LLM diễn đạt lại fact, hoặc một lượt bị rate-limit rơi về offline. Run không xác định: chạy lại có thể ra số hơi khác, khác với offline.

**Chi phí và rủi ro:**
- Tổng cộng ~119.5k input + ~10.2k output token trong 268 lượt gọi, mất khoảng 14 phút (2–4 giây/lượt, tuần tự). Bảng giá không được hard-code; chi phí thật tính từ số token này theo bảng giá hiện hành của provider. Riêng về hoá đơn, Advanced tốn hơn Baseline ở Standard (44k so với 29k input) nhưng rẻ hơn 2.5 lần ở Stress.
- 6/268 lượt (2.2%) bị `GoogleRateLimitError` ở gói miễn phí. Chúng được fallback và ghi rõ trong log thay vì bị giấu.
- Rủi ro: model có thể bị gỡ hoặc quá tải (404/503 như trên), nên phải chọn model bằng biến môi trường; dữ liệu hội thoại được gửi ra dịch vụ ngoài (ở đây chỉ dùng dataset giả lập); kết quả không lặp lại tuyệt đối; key lộ là rủi ro bảo mật (đã chặn bằng `.gitignore` và kiểm tra log).

**Test** (`test_live.py`, chat model giả, không mạng): `force_offline` không bao giờ dựng model live; Advanced gửi `User.md` + chỉ message hiện tại ở thread mới, và prompt/usage được đếm đúng; ở thread dài gửi summary thay vì toàn bộ 22 message; Baseline gửi toàn bộ thread và quên ở thread mới; lỗi provider rơi về offline và được đếm (cho cả hai agent); `--live` từ chối chạy khi thiếu credentials.

| Mã | Tiêu chí | Tự chấm |
|---|---|---:|
| C1 | Estimator | 5/5 |
| C2 | CRUD + path | 10/10 |
| C3 | Compact | 15/15 |
| C4 | Baseline + counter | 10/10 |
| C5 | Persistent recall | 15/15 |
| C6 | Correction, nhiễu, tách user | 9/10 — heuristic cue, có thể sai với cách nói vòng |
| C7 | Định nghĩa chỉ số | 10/10 |
| C8 | Giao thức benchmark | 10/10 |
| C9 | Test cá nhân | 5/5 |
| C10 | Báo cáo + bằng chứng | 9/10 — cần điền link repo/commit sau khi push |
| | **Bắt buộc** | **98/100** |
| B1 | Confidence threshold | 3/3 |
| B2 | Memory decay | 3/3 |
| B3 | Live mode | 4/4 — Gemini; recall Baseline live bị so khớp chuỗi làm "ảo" |
| | **Bonus** | **10/10** |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Claude Code (Anthropic) hỗ trợ đọc đề, đề xuất thiết kế và viết phần lớn code trong `memory_store.py`, hai agent, `benchmark.py`, test cá nhân, phần bonus B1/B2/B3 và bản nháp báo cáo này. Phần live dùng Google Gemini (`gemini-3.5-flash-lite`) qua key Google AI Studio của tôi. Tôi đã chạy lại toàn bộ lệnh kiểm tra, đọc output, đối chiếu `User.md`/summary thật với câu trả lời, và chạy mutation test để chắc test bắt được hành vi sai. Mọi số liệu trong báo cáo lấy từ log trong `lab/results/`.
- **Nguồn tham khảo:** tài liệu trong repo (`docs/contracts.md`, `docs/student_guide.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`), helper `vi_text.py`. Không dùng thư viện ngoài cho phần bắt buộc.
- **Khó khăn và quyết định tự giải thích được:**
  - Phân biệt nơi ở với địa danh nhiễu: chọn xử lý theo mệnh đề + cue đứng trước + danh sách phủ định/nhiễu thay vì chỉ lấy địa danh cuối câu (lấy địa danh cuối sẽ sai với "ở Huế chứ không còn ở Đà Nẵng").
  - Style trả lời được nói rải rác và diễn đạt khác nhau ("bullet ngắn", "giữ câu trả lời gọn", "3 bullet"): chuẩn hoá thành descriptor theo nhóm và gộp, thay vì giữ câu cuối cùng (câu cuối có thể không còn "ngắn gọn").
  - Counter theo `thread_id` nhưng state theo `user + thread`: giữ đúng interface của autograder mà vẫn tách lịch sử giữa người dùng.
  - Chấp nhận Advanced tốn prompt hơn ở hội thoại ngắn; không "tối ưu" bằng cách bỏ profile khỏi prompt vì như vậy đếm sai chi phí thật.
