# Báo cáo Lab Day 17 — Agent Knowledge Base

> Sao chép tệp này thành `REPORT.md` ở gốc repo. Tối đa 4 trang. Mỗi nhận định nên dẫn về một con số hoặc một câu hỏi cụ thể (`q11`, `q14`…).

**Họ tên:** Nguyễn Văn Lâm · **MSSV:** 2A202604115 · **Provider / model:** `LLM_PROVIDER=anthropic`, `MODEL_STRONG=claude-sonnet-5-5`, `MODEL_FAST=claude-haiku-5-5`

## 0. Đọc repo (mục 0.1)

1. **Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?**
   - **Công bằng giữa các hệ thống:** Mọi hệ thống đều gọi qua cùng `llm.chat()` trong `kb/llm.py` (cùng provider, cùng model `MODEL_STRONG`/`MODEL_FAST`, cùng cơ chế `max_tokens`), và các hệ thống có retrieval đều dùng chung hàm `generate()` cùng prompt `ANSWER_SYSTEM` (`max_tokens=500`) trong `kb/flat_rag.py`. Do đó khác biệt kết quả chỉ đến từ ngữ cảnh đầu vào. Ngoài ra, khi cache hit trong `llm.chat()`, thời gian gốc `row["sec"]` vẫn được cộng lại vào `Usage.seconds`; trong `kb/benchmark.py` (`run_one()`), `llm.reset_usage()` được gọi ngay sau khi hệ thống chạy xong nên token/chi phí của `judge()` không bị tính vào hệ thống.
   - **Cộng token từ các thread song song:** Mỗi thread giữ một bộ đếm `Usage` riêng thông qua `threading.local()` (`_local`). Trong `llm.imap()`, biến `parent = usage()` trỏ tới bộ đếm của thread gọi hàm; mỗi worker trong `ThreadPoolExecutor` gọi `reset_usage()` trước khi chạy, rồi trong khối `finally` lấy `child = reset_usage()` và gộp vào `parent` dưới `_lock` bằng `_merge(parent, child)`.

2. **Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?**
   - **Metadata:** Mỗi tệp `data/raw/<slug>.md` có 7 trường trong header front-matter (`kb/crawl.py`, `render()`): `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`. Khi nạp qua `read_page()`, dict trang có thêm `slug` và `markdown`.
   - **Mục đích sử dụng:**
     - `links` và `next` dùng ở **Part 3** (`kb/agentic_rag.py`, `tool_follow_links()`) để agent lần theo các trang được liên kết hoặc trang kế tiếp.
     - `section`, `next`, `links`, `symbols` dùng ở **Part 5** (`kb/graph_build.py`, `deterministic_layer()`) để dựng các cạnh không cần LLM: `IN_SECTION`, `NEXT`, `LINKS_TO`, `MENTIONS` và `MEMBER_OF` (tách `Object` từ `Symbol`). (`prev` được crawl để giữ đủ thông tin điều hướng trang.)

3. **Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua (ghi lại để đối chiếu ở mục 7)?**
   - `data/questions.json` có **25 câu** chia thành **6 loại (`type`)**: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1).
   - **Dự đoán:** `flat` RAG (lấy top-6 chunk BM25 một lần) có thể ổn ở `single_hop` (và nếu prompt từ chối tốt thì cả `unanswerable`), nhưng nhiều khả năng sẽ thua ở:
     - `conflict` (`q11`): cần đồng thời nhiều trang mâu thuẫn nhau (`graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-integrations-third-party-libraries`), top-6 chunk dễ nghiêng về một phía.
     - `multi_hop` và `cross_component`: cần tổng hợp từ 2–3 trang liên kết gián tiếp hoặc tách biệt component (ví dụ `q14` trỏ từ trang React sang trang JS Migration Guide).
     - `aggregation`: thông tin có thể bị rải qua nhiều section/chunk vượt quá giới hạn top-6.

## 1. Khám phá corpus

| Section | Số trang |
|---|---|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |
| **Tổng** | **110** |

- **Trang dài nhất / ngắn nhất** (theo độ dài `markdown`): dài nhất `graph-nexus-timeline-js-api` (41,246 ký tự), kế tiếp `graph-nexus-timeline-react-api` (34,757) và `graph-nexus-api` (19,027); ngắn nhất `examples-teammessages` (105 ký tự), kế tiếp `examples-projecttimeline` (119) và `examples-servicemap` (121).
- **Số cặp gần trùng** (Jaccard trên shingle 5 từ ≥ 0.5): **16 cặp khác section** đều giữa `timeline-js` và `timeline-react` (cao nhất `handling-time`: 0.978, `time-zones`: 0.967, `entities`: 0.853); ngoài ra có 1 cặp cùng section trong `installing` (`using-graph-nexus-with-react` ↔ `...-with-vue`: 0.568).
- **Top symbol API** (số trang xuất hiện): `Chart.load` (12), `Chart.layout` (10), `Chart.foreground` (8), tiếp theo nhóm 6 trang gồm `Graph.neighbours`, `Chart.expand`, `Chart.merge`, `Chart.options`, `Chart.setProperties`.

Nhận xét (2–4 câu): Corpus có tỉ lệ trùng lặp rất cao giữa `timeline-js` và `timeline-react` (16 cặp gần trùng, Jaccard tới 0.978), nên top-k chunk retrieval dễ bị bão hoà bởi các bản sao gần giống nhau. Độ dài trang rất lệch (105 đến 41,246 ký tự) và nhiều kiến thức nằm rải qua nhiều trang liên kết nhau (như `timeline-react-migration` trỏ sang `timeline-js-migration`), khiến truy hồi top-k một lần dễ bỏ sót ngữ cảnh. Ngoài ra còn có mâu thuẫn rải giữa các trang (ví dụ `graph-nexus-features-pdf-export` ghi *"Dependencies: None"* trong khi `graph-nexus-about-security` ghi xuất PDF cần *PDFKit* / *SVG-to-PDFKit*), nên nếu chỉ lấy được chunk từ một phía thì LLM sẽ trả lời sai.

## 2. Chunking, BM25, flat RAG

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| `q01` (single_hop) | `graph-nexus-integrations-webgl` | Có | Có |
| `q04` (single_hop) | `basics-combos`, `basics-layout-basics` | Có | Có |
| `q06` (multi_hop) | `features-self-links`, `features-graph-centrality` | Có | Có |
| `q11` (conflict) | `features-pdf-export`, `about-security`, `integrations-third-party-libraries` | Không đủ (thiếu trang) | Có đủ cả 3 |
| `q14` (cross_component) | `timeline-react-migration`, `timeline-js-migration` | Có | Có |
| `q17` (multi_hop) | `features-aggregate-links`, `about-alpha-beta-features` | Có | Có |
| `q23` (multi_hop) | `about-performance`, `basics-combos`, `basics-layout-basics` | Có | Có |

Tổng trên 23 câu có gold page trong `questions.json`: `heading` lấy đủ gold pages trong top-6 ở **20/23 câu**, nhỉnh hơn `fixed` (**19/23 câu**, riêng `q11` chỉ `heading` gom đủ cả 3 trang mâu thuẫn vào top-6; trên corpus cũng cho 808 chunk gọn hơn với median 386 ký tự so với 499 chunk median 1200 ký tự của `fixed`).

**Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?**
- **Breadcrumb** (`Page Title > H2 > H3`) gắn trực tiếp tên trang và tên mục vào mọi chunk con. Nhờ đó một đoạn ngắn như *"None. The PDF writer is built into Nexus..."* vốn không nhắc từ *"PDF"* hay *"Dependencies"* vẫn khớp được truy vấn *"PDF export"* / *"Dependencies"* thay vì bị rớt hạng.
- **Tokenizer tách `camelCase` và `dotted.names`** (ví dụ `GraphNexus.webGLSupport()` → giữ cả cụm lẫn các token con `graphnexus`, `webglsupport`, `web`, `gl`, `support`) giúp BM25 vừa khớp chính xác khi câu hỏi gọi đúng tên API, vừa khớp được khi người dùng hỏi bằng từ rời (*"WebGL support"*).

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01` (dừng ngay bước 1) | 1 | `answer(...)` | `sufficient=True` ngay từ lượt truy hồi đầu |
| `q25` (có `follow_links`, unanswerable) | 4 | `search('Svelte installation graph-nexus')` → `follow_links('graph-nexus')` → `open_page('graph-nexus-installing-installing-graph-nexus')` → `search('svelte')` | Bị kẹt (`added=0` ở bước 4) & chạm `max_steps=4`, `sufficient=False` (từ chối trả lời) |
| `q24` (unanswerable) | 4 | `search(...)` × 4 | Hết `max_steps=4`, `sufficient=False` (từ chối trả lời) |

Agentic tốn thêm bao nhiêu lời gọi LLM / token so với flat?
- Khi đủ ngữ cảnh ngay bước 1 (`q01`, `q14`): tốn thêm **+1 lời gọi** (`judge` tầng fast), tăng từ 1 call lên 2 calls (`q01`: 1,522 in / 345 out so với `flat` 915 in / 153 out; `q14`: 2,841 in / 878 out so với `flat` 1,622 in / 545 out).
- Khi gặp câu không có trong tài liệu (`q24`, `q25`): chạy đủ 4 bước nên tốn **5 lời gọi** (**5×** `flat`) và **10,686–14,577 token vào / 679–1,493 token ra** (gấp **7.4×–12.1×** token vào so với `flat`: 1,444 in ở `q24`, 1,204 in ở `q25`), dù kết quả cuối cùng vẫn từ chối giống `flat`.

## 4. Compiled wiki

- Dòng `CONFLICT:` tìm được (trích nguyên văn từ `data/wiki/export.md` / `_lint.md`):
  > `CONFLICT: PDF export is built into Nexus and needs no dependency, import or script tag [graph-nexus-features-pdf-export] vs PDF export uses PDFKit (optionally SVG-to-PDFKit) [graph-nexus-integrations-third-party-libraries] and requires importing PDFKit and optionally SVG-to-PDFKit as plugins [graph-nexus-about-security].`
  - **Kiểm tra trên trang gốc:** chính xác 100%. `data/raw/graph-nexus-features-pdf-export.md` ghi *"Dependencies: None. The PDF writer is built into Nexus..."*, trái ngược với `data/raw/graph-nexus-about-security.md` (*"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins"*) và `data/raw/graph-nexus-integrations-third-party-libraries.md` (*"PDF export uses PDFKit and can also use SVG-to-PDFKit"*). Tổng cộng `_lint.md` phát hiện **35 dòng `CONFLICT`** trên 22 chủ đề (cùng 16 trang trùng lặp đã gộp).
- Chi phí index wiki (`out/index_costs.json`): **132** lời gọi (110 fast + 22 strong), **307,874** token vào / **135,646** token ra (753.3s LLM time, ước tính **$0.9843**).

## 5. Knowledge graph

Tổng **971 node** và **3,807 cạnh** (chi phí index toàn bộ 110 trang: 110 lời gọi strong, 69,376 token vào / 157,711 token ra, **$1.7159**):

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Node `Symbol` / `Page` / `Section` / `Object` | 266 / 110 / 11 / 11 | `deterministic` |
| Node thực thể LLM (`Feature`, `Option`, `Value`, `Method`, `Component`, `Library`, `Mode`, `Event`) | 142 / 121 / 119 / 57 / 40 / 35 / 31 / 28 | `llm` |
| `MENTIONS` / `LINKS_TO` / `MEMBER_OF` / `IN_SECTION` / `NEXT` | 434 / 347 / 256 / 110 / 95 | `deterministic` |
| `CONFIGURED_BY` / `PART_OF` / `REQUIRES` / `DEFAULT_IS` / `ALTERNATIVE_TO` / `INCOMPATIBLE_WITH` / `IGNORES` / `REPLACED_BY` | 292 / 156 / 145 / 107 / 31 / 26 / 25 / 16 (tổng 798) | `llm` |
| `MENTIONED_IN` / `RELATED` | 1,039 / 728 | `derived` |

- **Tỉ lệ triple bị loại** (trên 801 triple thô do LLM sinh ra): sai ontology (quan hệ ngoài `RELATIONS` / rỗng) **0.00%** (0/801; không có type ngoài `ENTITY_TYPES`), sai evidence (`evidence_ok` False) **0.37%** (3/801), giữ lại **798/801** (99.63%).
- **3 triple hữu ích nhất:**
  1. `3D view -[INCOMPATIBLE_WITH]-> map mode` (`[graph-nexus-features-3d-view]`, *"Map mode is always 2D: `view3d` is ignored while a map is shown."*)
  2. `PDF export -[REQUIRES]-> PDFKit` (`[graph-nexus-integrations-third-party-libraries]`, *"PDF export uses PDFKit and can also use SVG-to-PDFKit."*)
  3. `map mode -[REQUIRES]-> Leaflet` (`[graph-nexus-about-security]`, *"Using map mode requires importing Leaflet as a third-party plugin."*)
- **1 triple sai lọt qua bộ lọc, và vì sao lọt:** `fitTo -[DEFAULT_IS]-> A4 portrait` (`[graph-nexus-features-pdf-export]`, evidence: `"'page' - A4 portrait (595 x 842)."`). Thực tế `fitTo` mặc định là kích thước chart trên màn hình (chỉ thành A4 portrait khi truyền `'page'`), nhưng triple vẫn lọt vì `evidence_ok()` chỉ kiểm tra đoạn trích dẫn có xuất hiện trên trang hay không (khớp chuỗi/≥70% từ), không kiểm tra quan hệ `DEFAULT_IS` có đúng ngữ nghĩa của đoạn trích đó hay không.

## 6. GraphRAG

- **q11: trang nào lọt vào subgraph? So với top-6 của flat:**
  - Với `HUB_DEGREE=40`, subgraph của `q11` gồm **224 node, 454 cạnh** và **50 trang** (bao gồm đủ cả 3 trang gold: `graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-integrations-third-party-libraries`, cùng các trang liên kết như `graph-nexus`, `graph-nexus-features-chart-export`, `graph-nexus-installing-using-graph-nexus-with-webpack`...). Trong top-40 `Facts` đã xuất hiện đủ cả 2 phía mâu thuẫn (`PDF export -[PART_OF]-> Nexus` từ `pdf-export` vs `PDF export -[REQUIRES]-> PDFKit` từ `about-security` và `third-party-libraries`). Top-6 đoạn văn (`MAX_PAGES=6`) của `graph` gồm `graph-nexus`, `features-pdf-export`, `features-chart-export`, `integrations-third-party-libraries`, `features-right-to-left-text`, `best-practices-image-formats`; `--hybrid` kéo thêm `about-security` từ `flat` top-4 và trả lời chỉ rõ mâu thuẫn kèm trích dẫn cả 3 trang gold.
  - So với `flat` top-6 (`heading`: `integrations-third-party-libraries`, `about-security`, `basics-architecture`, `graph-nexus`, `features-chart-export`, `features-pdf-export`): `flat` lấy đủ cả 3 trang gold ở dạng đoạn văn, còn `graph` mở rộng tới 50 trang và đưa sẵn cạnh quan hệ tường minh (`REQUIRES`, `PART_OF`) vào phần `Facts`.
- **Bỏ hub cut-off thì sao (số node, chất lượng câu trả lời):** Khi bỏ giới hạn `HUB_DEGREE`, subgraph của `q11` phình gần gấp đôi lên **412 node, 1,122 cạnh** và kéo theo **95/110 trang** (~86% toàn corpus). Với `q11`, top-6 đoạn văn vẫn trụ được nhờ điểm BM25 và `_edge_score`, nhưng việc lan qua các node bậc cao làm nhiều trang không liên quan (Timeline, Examples...) chen vào subgraph, gây loãng tập fact và giảm độ tập trung ngữ cảnh.

## 7. Benchmark

Dán bảng chính từ `out/benchmark.md`:

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|

1. Hệ thống thắng ở từng loại câu, và vì sao (1–2 câu cụ thể làm dẫn chứng): …
2. Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai: …
3. Điểm hoà vốn của wiki / graph (cách tính và kết quả): …
4. Kiểm tra tay 5 câu: đồng ý với judge …/5. Thiên lệch có thể có khi judge cùng model với generator: …

Giới hạn của kết quả (cỡ mẫu, số lần chạy, giá token có thật hay placeholder): …

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn … vì …"*

(3–5 câu, dựa trên số liệu ở mục 7.)
