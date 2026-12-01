# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Văn Lâm · **MSSV:** 2A202604115 · **Provider / model:** `LLM_PROVIDER=anthropic`, `MODEL_STRONG=claude-sonnet-5-5`, `MODEL_FAST=claude-haiku-5-5`

## 0. Đọc repo (mục 0.1)

1. **Benchmark công bằng & cộng token đa luồng (`kb/llm.py`, `kb/flat_rag.py`, `kb/benchmark.py`):** Mọi hệ thống đều gọi chung `llm.chat()` (cùng model, `max_tokens`, cache hit cộng lại latency gốc `row["sec"]`) và các hệ thống có retrieval dùng chung `generate()` với `ANSWER_SYSTEM` (`max_tokens=500`), nên khác biệt chỉ đến từ ngữ cảnh. `run_one()` gọi `llm.reset_usage()` trước khi chấm `judge()` nên chi phí judge không cộng vào hệ thống. Với xử lý song song, mỗi luồng có `Usage` riêng qua `threading.local()` (`_local`); trong `llm.imap()`, worker reset đầu lượt rồi ở `finally` gọi `_merge(parent, child)` dưới `_lock` để cộng vào bộ đếm của luồng cha.
2. **Metadata trong `data/raw/` (`kb/crawl.py`):** Front-matter gồm 7 trường: `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`; `read_page()` thêm `slug` và `markdown`. `links` và `next` dùng ở **Part 3** (`tool_follow_links()`); `section`, `next`, `links`, `symbols` dùng ở **Part 5** (`deterministic_layer()`) để tạo cạnh `IN_SECTION`, `NEXT`, `LINKS_TO`, `MENTIONS`, `MEMBER_OF`.
3. **Các loại câu trong `questions.json` & dự đoán:** 25 câu thuộc 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). **Dự đoán:** `flat` RAG (top-6 một lượt) dễ thua ở `conflict` (`q11`, cần đủ 3 trang trái ngược), `multi_hop`/`cross_component` (ghép nhiều trang, ví dụ `q14`), và `aggregation` (ý rải nhiều đoạn vượt top-6).

## 1. Khám phá corpus

| Section | Trang | Section | Trang | Section | Trang |
|---|---|---|---|---|---|
| `timeline-js` | 24 | `installing` | 10 | `about` | 5 |
| `timeline-react` | 21 | `basics` | 8 | `graph-nexus` | 3 |
| `examples` | 13 | `best-practices` | 7 | `site` | 1 |
| `features` | 12 | `integrations` | 6 | **Tổng** | **110** |

- **Dài nhất / ngắn nhất (`len(markdown)`):** Dài nhất `graph-nexus-timeline-js-api` (41,246 ký tự), `...-react-api` (34,757), `graph-nexus-api` (19,027); ngắn nhất `examples-teammessages` (105 ký tự), `examples-projecttimeline` (119), `examples-servicemap` (121).
- **Gần trùng (Jaccard shingle 5 từ ≥ 0.5):** **16 cặp khác section** đều giữa `timeline-js` và `timeline-react` (cao nhất `handling-time` 0.978, `time-zones` 0.967, `entities` 0.853); thêm 1 cặp cùng section `installing` (`...-with-react` ↔ `...-with-vue`: 0.568).
- **Top symbol (số trang):** `Chart.load` (12), `Chart.layout` (10), `Chart.foreground` (8), nhóm 6 trang gồm `Graph.neighbours`, `Chart.expand`, `Chart.merge`, `Chart.options`, `Chart.setProperties`.

**Nhận xét:** Corpus có 16 cặp gần trùng `timeline-js`/`timeline-react` dễ chiếm hết slot top-k, chênh lệch độ dài tới ~400× (105–41,246 ký tự) và nhiều kiến thức rải qua nhiều trang liên kết (như `timeline-react-migration` → `timeline-js-migration`). Ngoài ra còn có mâu thuẫn giữa các trang (ví dụ `features-pdf-export` ghi *"Dependencies: None"* trong khi `about-security` yêu cầu *PDFKit*), nên truy hồi chunk một lượt dễ thiếu ngữ cảnh hoặc chỉ thấy một phía.

## 2. Chunking, BM25, flat RAG

| Câu hỏi | Gold page | `fixed` top-6 đủ? | `heading` top-6 đủ? |
|---|---|---|---|
| `q01` (single_hop) | `integrations-webgl` | Có | Có |
| `q04` (single_hop) | `basics-combos`, `basics-layout-basics` | Có | Có |
| `q06` (multi_hop) | `features-self-links`, `features-graph-centrality` | Có | Có |
| `q11` (conflict) | `features-pdf-export`, `about-security`, `integrations-third-party-libraries` | Không | Có |
| `q14` (cross_component) | `timeline-react-migration`, `timeline-js-migration` | Có | Có |
| `q17` (multi_hop) | `features-aggregate-links`, `about-alpha-beta-features` | Có | Có |
| `q23` (multi_hop) | `about-performance`, `basics-combos`, `basics-layout-basics` | Có | Có |

Trên 23 câu có gold page, `heading` gom đủ gold trong top-6 ở **20/23 câu** vs `fixed` **19/23 câu** (riêng `q11` chỉ `heading` lấy đủ cả 3 trang); corpus tách thành 808 chunk gọn (median 386 ký tự) vs 499 chunk của `fixed` (median 1200). **Vai trò breadcrumb & tokenizer:** Breadcrumb (`Title > H2 > H3`) giữ tên trang/mục trên mọi chunk nên đoạn ngắn không nhắc lại chủ đề vẫn khớp BM25; tokenizer tách `camelCase` và `dotted.names` (`GraphNexus.webGLSupport` → `graph`, `nexus`, `web`, `gl`, `support`) giúp khớp cả khi câu hỏi gọi đúng tên API lẫn khi mô tả bằng từ rời.

## 3. Agentic loop

| Câu | Bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01` (dừng bước 1) | 1 | `answer(...)` | `sufficient=True` ngay từ tìm kiếm đầu |
| `q25` (có `follow_links`) | 4 | `search('Svelte...')` → `follow_links('graph-nexus')` → `open_page('...-installing-...')` → `search('svelte')` | Kẹt (`added=0`) & chạm `max_steps=4`, `sufficient=False` |
| `q24` (unanswerable) | 4 | `search(...)` × 4 | Hết `max_steps=4`, `sufficient=False` |

**Chi phí so với `flat`:** Khi dừng ngay bước 1 (`q01`, `q14`), agentic tốn thêm **+1 call `judge`** (tổng 2 calls; `q01`: 1,522 in / 345 out vs `flat` 915 in / 153 out; `q14`: 2,841 in / 878 out vs `flat` 1,622 in / 545 out). Với câu unanswerable (`q24`, `q25`), agentic chạy hết 4 bước nên tốn **5 calls** (**5×** `flat`) và **10,686–14,577 token vào** (**7.4×–12.1×** `flat`) dù vẫn từ chối.

## 4. Compiled wiki

- **Dòng `CONFLICT:` trích nguyên văn (`data/wiki/export.md` / `_lint.md`):**
  > `CONFLICT: PDF export is built into Nexus and needs no dependency, import or script tag [graph-nexus-features-pdf-export] vs PDF export uses PDFKit (optionally SVG-to-PDFKit) [graph-nexus-integrations-third-party-libraries] and requires importing PDFKit and optionally SVG-to-PDFKit as plugins [graph-nexus-about-security].`
- **Kiểm tra trang gốc:** Chính xác (`features-pdf-export.md` ghi *"Dependencies: None. The PDF writer is built into Nexus..."*, trái với `about-security.md` và `integrations-third-party-libraries.md` yêu cầu `PDFKit`/`SVG-to-PDFKit`). Tổng `_lint.md` tìm được **35 dòng `CONFLICT`** trên 22 chủ đề (gộp 16 bản trùng).
- **Chi phí index (`out/index_costs.json`):** **132** lời gọi (110 fast + 22 strong), **307,874** in / **135,646** out (753.3s, **0.9843 USD**).

## 5. Knowledge graph

Tổng **971 node**, **3,807 cạnh** (index 110 trang: 110 strong calls, 69,376 in / 157,711 out, **1.7159 USD**):

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Node `Symbol` / `Page` / `Section` / `Object` | 266 / 110 / 11 / 11 | `deterministic` |
| Node thực thể LLM (`Feature`, `Option`, `Value`, `Method`, `Component`, `Library`, `Mode`, `Event`) | 142 / 121 / 119 / 57 / 40 / 35 / 31 / 28 | `llm` |
| Cạnh `MENTIONS` / `LINKS_TO` / `MEMBER_OF` / `IN_SECTION` / `NEXT` | 434 / 347 / 256 / 110 / 95 | `deterministic` |
| Cạnh LLM (`CONFIGURED_BY`, `PART_OF`, `REQUIRES`, `DEFAULT_IS`, `ALTERNATIVE_TO`, `INCOMPATIBLE_WITH`, `IGNORES`, `REPLACED_BY`) | 292 / 156 / 145 / 107 / 31 / 26 / 25 / 16 (tổng 798) | `llm` |
| Cạnh `MENTIONED_IN` / `RELATED` | 1,039 / 728 | `derived` |

- **Tỉ lệ bị loại (trên 801 triple thô):** sai ontology **0.00%** (0/801), sai evidence **0.37%** (3/801), giữ lại **798/801** (99.63%).
- **3 triple hữu ích nhất:** `3D view -[INCOMPATIBLE_WITH]-> map mode` (`[features-3d-view]`), `PDF export -[REQUIRES]-> PDFKit` (`[integrations-third-party-libraries]`), `map mode -[REQUIRES]-> Leaflet` (`[about-security]`).
- **1 triple sai lọt lưới:** `fitTo -[DEFAULT_IS]-> A4 portrait` (`[features-pdf-export]`, evidence `"'page' - A4 portrait (595 x 842)."`). Thực tế `fitTo` mặc định là kích thước màn hình (chỉ A4 khi truyền `'page'`), nhưng vẫn lọt vì `evidence_ok()` chỉ khớp chuỗi/từ khóa chứ không kiểm tra đúng ngữ nghĩa quan hệ.

## 6. GraphRAG

- **`q11` subgraph vs `flat` top-6:** Với `HUB_DEGREE=40`, subgraph có **224 node, 454 cạnh, 50 trang** (đủ cả 3 trang gold và cả 2 phía mâu thuẫn trong top-40 `Facts`). `graph` chọn 6 trang (`graph-nexus`, `features-pdf-export`, `features-chart-export`, `integrations-third-party-libraries`, `features-right-to-left-text`, `best-practices-image-formats`); `--hybrid` bổ sung `about-security` từ `flat` và chỉ rõ mâu thuẫn đủ 3 trang gold. So với `flat` top-6 (`integrations-third-party-libraries`, `about-security`, `basics-architecture`, `graph-nexus`, `features-chart-export`, `features-pdf-export`), `flat` lấy đủ 3 trang ở dạng văn bản còn `graph` cung cấp thêm cạnh quan hệ tường minh (`REQUIRES`, `PART_OF`).
- **Bỏ hub cut-off:** Subgraph `q11` phình lên **412 node, 1,122 cạnh, 95/110 trang** (~86% corpus). Dù top-6 đoạn văn của `q11` vẫn trụ được nhờ BM25/`_edge_score`, việc lan qua hub kéo nhiều trang không liên quan làm loãng ngữ cảnh.

## 7. Benchmark

Bảng chính từ `out/benchmark.md` (25 câu · `claude-sonnet-5-5` cho generator & judge, không tính phí judge · giá cấu hình strong 2/10 USD, fast 0.10/0.50 USD per 1M tokens):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 32% | 0% | 10.07 | 1.0 | 1 / 424 | 0.0042 | 0 |
| flat | 92% | 93% | 4.60 | 1.0 | 629 / 108 | 0.0023 | 0 |
| agentic | 92% | 92% | 11.34 | 2.4 | 2011 / 309 | 0.0026 | 0 |
| wiki | 82% | 98% | 5.97 | 1.0 | 1509 / 88 | 0.0039 | 0 |
| graph | 76% | 85% | 11.35 | 1.0 | 2043 / 109 | 0.0052 | 0 |
| hybrid | 92% | 98% | 6.39 | 1.0 | 2229 / 111 | 0.0056 | 0 |

| Accuracy theo `type` | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| `aggregation` (n=2) / `conflict` (n=1) | 25% / 50% | 75% / 50% | **100%** / 50% | 75% / 50% | 75% / **100%** | 75% / **100%** |
| `cross_component` (n=3) / `multi_hop` (n=4) | 17% / 25% | **100%** / **88%** | 83% / **88%** | 67% / **88%** | 50% / 62% | **100%** / **88%** |
| `single_hop` (n=13) / `unanswerable` (n=2) | 42% / 0% | **96%** / **100%** | **96%** / **100%** | 85% / **100%** | 81% / **100%** | 92% / **100%** |

1. **Hệ thống thắng từng loại:** `flat` & `hybrid` dẫn đầu `single_hop`/`cross_component`/`multi_hop` (nhờ `heading_chunks` + tokenizer nên `flat` thắng 100% ở `cross_component` như `q09`, `q14`, trái dự đoán mục 0.1.3; `graph` tụt ở `q14`, `q18` do chỉ lấy 1 chunk/trang). `agentic` thắng `aggregation` (**100%**) nhờ tự tìm thêm `betweenness` ở `q07`. `graph`/`hybrid` thắng `conflict` (`q11`: **100%** vs 50% ở `flat`/`wiki` vì `Facts` đặt hai vế đối lập cạnh nhau). Nhóm `unanswerable` cả 5 hệ thống retrieval đều đạt **100%**.
2. **Recall vs Accuracy:** Recall cao chưa đủ: `wiki` recall **98%** nhưng accuracy chỉ **82%** do tóm tắt bỏ sót chi tiết (`q18` thiếu *"roughly once a year"* → 0.5; `q09` `recall=1.0` vẫn 0.0). Nhiều trường hợp `recall=1.0` nhưng `score < 1.0`: `flat` ở `q07` (thiếu chunk `betweenness`), `flat` ở `q11` (không nêu mâu thuẫn), `graph` ở `q19` (chọn sai chunk của trang `installing-upgrading` → 0.0). Ngược lại `graph` ở `q11` chỉ có `recall=0.67` trong `Passages` vẫn đạt 1.0 nhờ fact thứ 3 nằm sẵn ở `Facts`.
3. **Điểm hoà vốn:** `break-even = index_cost / (cost/q_baseline - cost/q_indexed)`. `wiki` (index 0.9843 USD, query 0.00390 USD/câu) và `graph` (index 1.7159 USD, query 0.00518 USD/câu) đều **đắt hơn** `flat` (0.00234 USD/câu) và `agentic` (0.00261 USD/câu) trên mỗi câu vì context dài gấp **2.4×–3.5×** `flat` (1,509–2,229 vs 629 input tokens), nên **không bao giờ hoà vốn** bằng tiền query.
4. **Kiểm tra tay 5 câu & bootstrap 95% CI:** Đồng ý với judge **4/5 (80%)**: đồng ý `[flat | q07]` (0.5), `[flat | q11]` (0.5), `[graph | q18]` (0.0), `[hybrid | q09]` (1.0); **không đồng ý** `[closed_book | q04]` vì judge chấm `1.0` dù model đoán *"arranged in a circle"* sai tên arrangement thật là `lens` (thể hiện *self-preference / plausibility bias* khi judge cùng model với generator). Bootstrap 95% CI (1,000 lần trên 25 câu, hiệu `system - flat`): `closed_book` `[-74.0, -46.0]` pp, `agentic` `[-6.0, +6.0]` pp, `hybrid` `[-8.0, +8.0]` pp, `wiki` `[-20.0, -2.0]` pp, `graph` `[-32.0, -4.0]` pp — với $n=25$, cần chênh > ~8–10 điểm % mới chắc chắn khác 0.

**Giới hạn:** Cỡ mẫu nhỏ ($n = 25$, `conflict` chỉ có 1 câu), chạy 1 lần mỗi hệ thống, judge dùng cùng model với generator, và chi phí USD tính theo giá mặc định tham chiếu trong `.env` (không phải hóa đơn thực tế từ nhà cung cấp API).

**Bonus — Global summaries (`kb.graph_rag --global-eval`):** Dùng `louvain_communities` gom đồ thị thành **13 cộng đồng** (`C00`–`C12`; tóm tắt trên `MODEL_FAST` hết 13 calls, 25,244 in / 7,957 out, **0.0065 USD**). Chạy Map-Reduce trên 2 câu `aggregation` (tổng 27 calls, **0.0017 USD**) đạt **25%** (so với `agentic` 100%, `flat`/`graph`/`hybrid` 75%): `q07` đạt **0.5** (`recall=1.0`, định vị đúng `C04` và nêu được cả `betweenness`, `PageRank`, `eigencentrality` nhưng bị trừ vì ghép thêm `Degree`/`Closeness` từ cạnh `direction`); `q21` đạt **0.0** (từ chối vì bước trích 12 triple/trang ở Part 5 bỏ sót danh sách 17 ngôn ngữ không hỗ trợ). Kết quả cho thấy Global summaries chỉ xây từ triple đồ thị không thay thế được văn bản gốc ở câu hỏi liệt kê chi tiết.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` RAG (`heading_chunks` + tokenizer tách `camelCase`)** làm hệ thống mặc định, và nâng cấp lên **`hybrid` (`graph` + `flat`)** nếu tài liệu có nhiều quy tắc tương tác hoặc mâu thuẫn chéo giữa các trang."*

Trên corpus 110 trang, `flat` đạt accuracy ngang đỉnh (**92%**, CI khác biệt với `agentic`/`hybrid` đều chứa 0), nhanh nhất (**4.60s**), rẻ nhất (**0.0023 USD/câu**) và **0 USD chi phí index**. Tuy nhiên `hybrid` đạt **93.8%** trên nhóm `multi_hop + cross_component + conflict` (vs **87.5%** của `flat`) và là hệ thống duy nhất giữ **92%** tổng thể đồng thời đạt **100%** ở `conflict` (`q11`), nên đáng đầu tư (1.72 USD index, +0.0032 USD/câu) khi cần phát hiện mâu thuẫn. Ngược lại `wiki` (82%) và `graph` đơn lẻ (76%) không đáng dùng độc lập.
