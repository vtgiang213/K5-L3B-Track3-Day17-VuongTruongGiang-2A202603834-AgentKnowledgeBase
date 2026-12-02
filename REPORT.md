# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Vương Trường Giang · **MSSV:** 2A202603834 · **Provider / model:** `LLM_PROVIDER=anthropic`, `MODEL_STRONG=claude-sonnet-5-5`, `MODEL_FAST=claude-haiku-5-5`

## 0. Đọc repo (mục 0.1)

1. Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?
**Trả lời:** Các hệ thống benchmark đều gọi chung `llm.chat()` qua một client provider-agnostic với cách chọn model và giới hạn token thống nhất; ngữ cảnh đưa cho LLM là phần thay đổi giữa các hệ thống. Cache theo model, system prompt, prompt và `max_tokens` giúp chạy lại ổn định và không phải gọi lại API khi cache hit. Mỗi worker có bộ đếm token riêng theo thread; `imap()` lấy số liệu của worker rồi cộng vào bộ đếm của thread gọi nó bằng `_merge()` (có lock), nên token của các tác vụ song song không bị mất.
2. Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?
**Trả lời:** Một trang có metadata `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`; `load_pages()` bổ sung `slug` và `markdown`. `prev/next` ghi các trang liền kề trong tài liệu, `links` ghi trang tài liệu được liên kết, còn `symbols` ghi các API anchor được nhắc tới. Các liên kết điều hướng và tham chiếu có thể hỗ trợ mở rộng tri thức/đồ thị; `symbols` được dùng để tạo quan hệ mention trong knowledge graph. `section` giúp phân nhóm và so sánh trang; `markdown` là nội dung dùng cho chunking và retrieval.
3. Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua (ghi lại để đối chiếu ở mục 7)?
**Trả lời:** `questions.json` có 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `conflict` (1), `unanswerable` (2). Dự đoán flat RAG dễ yếu hơn ở `multi_hop`, `cross_component`, `aggregation` và `conflict`, vì câu trả lời có thể cần ghép bằng chứng từ nhiều trang hoặc đối chiếu các nguồn mâu thuẫn.

## 1. Khám phá corpus

| Section | Số trang |
|---|---:|
| about | 5 |
| basics | 8 |
| best-practices | 7 |
| examples | 13 |
| features | 12 |
| graph-nexus | 3 |
| installing | 10 |
| integrations | 6 |
| site | 1 |
| timeline-js | 24 |
| timeline-react | 21 |

Trang dài nhất: `graph-nexus-timeline-js-api` (42.577 ký tự Markdown) · Trang ngắn nhất: `examples-teammessages` (109 ký tự Markdown) · Số cặp gần trùng: 16 · Top symbol: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8).

**Nhận xét (2–4 câu): đặc điểm nào làm chunk-level retrieval khó?**

Số cặp gần trùng được tính bằng Jaccard trên shingle 5 từ, chỉ so sánh trang thuộc section khác nhau; ngưỡng là 0,5. Corpus có độ dài trang không đồng đều: trang dài có thể tạo nhiều chunk và làm tăng số ứng viên cần xếp hạng. Ngoài ra, tài liệu `timeline-js` và `timeline-react` mô tả cùng tính năng cho hai môi trường khác nhau; các trang tương tự, như *handling time* (Jaccard 0,978), có thể khiến retrieval đưa ra kết quả trùng lặp hoặc lẫn chi tiết giữa JavaScript thuần và React.

## 2. Chunking, BM25, flat RAG

| ID / question (English, verbatim) | Gold pages | `fixed` gold pages in top-6 | `heading` gold pages in top-6 |
|---|---|---:|---:|
| q03 — Which layout is used when chart.layout() or chart.expand() is called without specifying a layout, and what kind of layout is it? | `graph-nexus-basics-layout-basics` | 1/1 | 1/1 |
| q04 — What is the default arrangement for nodes inside an open circular combo, and inside an open rectangular combo? | `graph-nexus-basics-combos`; `graph-nexus-basics-layout-basics` | 2/2 | 2/2 |
| q05 — What happens to self links loaded onto a chart by default, and how do I enable them? | `graph-nexus-features-self-links` | 1/1 | 1/1 |
| q06 — If my chart has self links enabled, will they change a node's PageRank or degree score? | `graph-nexus-features-self-links`; `graph-nexus-features-graph-centrality` | 2/2 | 2/2 |
| q11 — Does PDF export in Nexus require any third-party library? | `graph-nexus-features-pdf-export`; `graph-nexus-about-security`; `graph-nexus-integrations-third-party-libraries` | 2/3 | 3/3 |

Các câu hỏi trong bảng được giữ nguyên tiếng Anh từ `data/questions.json`; số liệu là so sánh BM25-only, không bật embeddings. Coverage tính số trang gold khác nhau xuất hiện trong top-6 chunks. `heading` tìm được thêm trang `graph-nexus-features-pdf-export` ở q11 (3/3 so với 2/3 của `fixed`); bốn câu còn lại hoà nhau.

**Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?**

Breadcrumb lặp lại tên section trong từng chunk, giúp BM25 khớp chủ đề với chunk thuộc đúng mục. Tokenizer tách `camelCase` thành các từ thành phần để truy vấn có thể khớp với thuật ngữ trong mã, kể cả khi dấu viết hoa nằm giữa từ. Năm câu là mẫu nhỏ, nên chưa đủ kết luận `heading` luôn tốt hơn.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---:|---|---|
| How can I check whether the user's device supports WebGL rendering in Nexus? | 1 | `answer` | Evidence ban đầu đủ; `sufficient=True`. |
| From the 3D View page, follow the documentation navigation to the next page and tell me its page slug. | 2 | `follow_links(graph-nexus-features-3d-view)` → `answer(graph-nexus-features-aggregate-links)` | Sau khi lấy danh sách liên kết, judge xác nhận đủ bằng chứng. |
| q24 — How much does a commercial Nexus license cost per developer seat? | 4 | `search` × 4, lần lượt truy vấn giá commercial license/seat, license cost, commercial-use terms, licence fee | Hết giới hạn 4 bước khi vẫn thiếu bằng chứng; generator trả lời “The documentation does not cover this.” |

**Agentic tốn thêm bao nhiêu lời gọi LLM / token so với flat?**

Mỗi bước agentic gọi judge một lần và cuối cùng gọi generator một lần; flat chỉ gọi generator một lần. Theo trace này, agentic dùng thêm 1 lời gọi ở câu WebGL, thêm 2 ở câu `follow_links`, và thêm 4 ở q24. Output `context_tokens` lần lượt là 366, 665 và 2.043.

## 4. Compiled wiki

- Dòng `CONFLICT:` tìm được (trích nguyên văn) và kết quả kiểm tra trên trang gốc:
  **Trả lời:** Trong `data/wiki/map-mode.md`: `CONFLICT: Leaflet must be loaded into the page by the application before map mode is shown, and map mode needs extra dependencies not included in the basic package [graph-nexus-basics-map-mode] vs the Leaflet library ships inside the package and loads only when a chart switches to a map [site].` Kiểm tra hai trang gốc xác nhận điểm bất đồng: `graph-nexus-basics-map-mode.md` yêu cầu nạp Leaflet.js trước khi bật map mode; `site.md` nói Leaflet đi kèm package và tự nạp khi chart chuyển sang map.
- Chi phí index wiki (`out/index_costs.json`):
  **Trả lời:** **$0,6973**, gồm 122 lời gọi LLM, 290.895 input tokens và 97.864 output tokens.

## 5. Knowledge graph

Build đầy đủ tạo **1.100 node và 4.070 cạnh**. Các node Page/Section/Symbol/Object đến từ lớp deterministic; entity còn lại được trích bởi LLM.

| Loại node / quan hệ | Số lượng | Lớp |
|---|---:|---|
| Page | 110 | deterministic |
| Section | 11 | deterministic |
| Symbol | 266 | deterministic |
| Object | 12 | deterministic |
| Feature | 200 | LLM |
| Option | 144 | LLM |
| Value | 102 | LLM |
| Component | 66 | LLM |
| Method | 65 | LLM |
| Library | 55 | LLM |
| Mode | 39 | LLM |
| Event | 30 | LLM |
| `IN_SECTION` | 110 | deterministic |
| `NEXT` | 95 | deterministic |
| `LINKS_TO` | 347 | deterministic |
| `MENTIONS` | 434 | deterministic |
| `MEMBER_OF` | 434 | deterministic |
| `MENTIONED_IN` | 1.196 | derived |
| `RELATED` | 604 | derived |
| `CONFIGURED_BY` | 236 | LLM |
| `REQUIRES` | 206 | LLM |
| `PART_OF` | 149 | LLM |
| `DEFAULT_IS` | 93 | LLM |
| `ALTERNATIVE_TO` | 59 | LLM |
| `IGNORES` | 41 | LLM |
| `INCOMPATIBLE_WITH` | 40 | LLM |
| `REPLACED_BY` | 26 | LLM |

- Tỉ lệ triple bị loại: có bao nhiêu % sai ontology và bao nhiêu % sai evidence?
  **Trả lời:** Trong 850 triple parse được, sai ontology **0/850 (0%)**, sai evidence **0/850 (0%)**. Có thêm 3 phản hồi LLM không parse được; chúng không có candidate triple để tính vào mẫu.
- 3 triple hữu ích nhất là những triple nào?
  **Trả lời:** `map mode -REQUIRES-> Leaflet.js` [graph-nexus-basics-map-mode]; `GraphNexus.mode -DEFAULT_IS-> network mode` [graph-nexus-basics-map-mode]; `extents -INCOMPATIBLE_WITH-> map mode` [graph-nexus-basics-map-mode].
- 1 triple sai lọt qua bộ lọc là gì, và vì sao lọt?
  **Trả lời:** `organic -DEFAULT_IS-> chart.layout` [graph-nexus-basics-layout-basics]. Nguồn nói organic là layout mặc định của `chart.layout()`, nên hướng quan hệ bị đảo. Evidence là câu trích đúng; bộ lọc hiện kiểm tra quote và ontology nhưng chưa kiểm tra ý nghĩa/hướng của quan hệ.

## 6. GraphRAG

- q11: trang nào lọt vào subgraph? So với top-6 của flat?
  **Trả lời:** Với q11 (*Does PDF export in Nexus require any third-party library?*), GraphRAG chọn top-6: `graph-nexus-features-chart-export`, `graph-nexus-features-pdf-export`, `graph-nexus`, `graph-nexus-integrations-third-party-libraries`, `graph-nexus-about-security`, `graph-nexus-installing-using-graph-nexus-with-plain-javascript`. Cả ba trang gold đều có mặt (**3/3**). Flat BM25 top-6 là `graph-nexus-integrations-third-party-libraries`, `graph-nexus-about-security`, `graph-nexus-basics-architecture`, `graph-nexus`, `graph-nexus-features-chart-export`, `graph-nexus-features-pdf-export`; cũng có đủ **3/3** trang gold.
- Bỏ hub cut-off thì sao (số node, chất lượng câu trả lời)?
  **Trả lời:** Subgraph tăng từ **204 node / 448 cạnh** lên **334 node / 898 cạnh** (+130 / +450), nhưng top-6 trang và coverage gold không đổi. Vì vậy, với q11, bỏ cut-off làm đồ thị lớn hơn mà chưa tăng độ phủ evidence. Đây là so sánh retrieval/context, không phải đánh giá hai câu trả lời LLM đã sinh.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 12% | 0% | 5.34 | 1.0 | 80 / 477 | 0.0049 | 0 |
| flat | 94% | 93% | 3.52 | 1.0 | 1587 / 217 | 0.0053 | 0 |
| agentic | 96% | 92% | 3.89 | 2.2 | 3066 / 427 | 0.0050 | 0 |
| wiki | 62% | 96% | 2.64 | 1.0 | 3186 / 231 | 0.0087 | 0 |
| graph | 78% | 83% | 2.88 | 1.0 | 4311 / 252 | 0.0111 | 0 |
| hybrid | 94% | 98% | 2.64 | 1.0 | 4556 / 248 | 0.0116 | 0 |

1. Hệ thống thắng ở từng loại câu, và vì sao (1–2 câu cụ thể làm dẫn chứng):
   **Trả lời:** aggregation: agentic/wiki 100%; conflict: graph/hybrid 100% (q11); cross-component: flat/agentic/hybrid 100%; multi-hop: flat/agentic 88%; single-hop: flat/agentic/hybrid 100%; unanswerable: mọi hệ thống trừ closed-book đều 100%. Mẫu nhỏ nên các mức này chỉ mô tả 25 câu đã kiểm tra. Ở q11, graph và hybrid nêu rõ hai phía mâu thuẫn về PDFKit nên được 1.0; flat chỉ trình bày một phía nên được 0.5.
2. Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai:
   **Trả lời:** Recall không dự đoán đầy đủ accuracy. q11 flat có recall 1.0 nhưng chỉ được 0.5 vì bỏ sót mâu thuẫn; wiki q01 có recall 1.0 nhưng trả lời “docs không đề cập”, được 0.0. Ngược lại, flat q09/q10 trả lời đúng với recall 0.5, vì một trang gold đã đủ cho các facts được hỏi.
3. Điểm hoà vốn của wiki / graph (cách tính và kết quả):
   **Trả lời:** Chi phí hỏi trung bình flat là $0.0053/câu, wiki $0.0087 và graph $0.0111. Wiki tốn thêm $0.0034/câu và graph thêm $0.0058/câu so với flat; do đó không có điểm hoà vốn bằng tiết kiệm chi phí hỏi. Cộng chi phí index một lần ($0.6973 wiki; $1.3046 graph) chỉ làm tổng chi phí cao hơn.
4. Kiểm tra tay 5 câu: đồng ý với judge bao nhiêu trên 5? Thiên lệch nào có thể có khi judge dùng cùng model với generator?
   **Trả lời:** Kiểm tra tay câu trả lời **flat** cho q01–q05, đối chiếu facts mong đợi trong `questions.json`: đồng ý judge **5/5**. Judge dùng cùng model Sonnet 5.5 với generator nên có thể ưu ái kiểu diễn đạt quen thuộc hoặc câu trả lời dài, và có thể chia sẻ cùng điểm mù; mẫu kiểm tay chỉ gồm 5 câu.

Giới hạn của kết quả (cỡ mẫu, số lần chạy, giá token có thật hay placeholder):

**Trả lời:** So sánh paired bootstrap 1.000 lần trên 25 điểm từng câu, CI 95% cho chênh lệch điểm so với flat: agentic **+2 điểm % [0, +6]**, hybrid **0 [-6, +6]**, graph **-16 [-30, -4]**, wiki **-32 [-48, -16]**. Khoảng của agentic chạm 0 và hybrid chứa 0, nên chưa đủ bằng chứng hai hệ thống này hơn flat; graph và wiki thấp hơn trong mẫu này. Giới hạn: 25 câu, chỉ một lượt mỗi cặp hệ thống/câu hỏi; các loại câu chỉ có 1–13 câu. Judge cost không nằm trong bảng. Theo mức giá được ghi trong lần chạy, chi phí sinh câu trả lời benchmark là **$1.1683**; cộng index wiki + graph là khoảng **$3.1702**, chưa tính judge. Giá strong $2/$10 và fast $0.1/$0.5 trên 1M token; nếu `.env` còn dùng giá mẫu thì đây chỉ là ước tính, không phải hóa đơn thực tế.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn flat RAG làm mặc định, rồi chỉ thêm agentic retrieval khi câu hỏi cần tìm nối nhiều nguồn."*

Flat đạt 94% với $0.0053/câu; agentic tăng lên 96% nhưng cần trung bình 2.24 lời gọi và 3.066 input token/câu. Hybrid đạt 94%, recall cao nhất 98% và latency thấp nhất cùng wiki (2.64 giây), nhưng tốn $0.0116/câu; graph riêng chỉ đạt 78%. Với 25 câu này, chi phí index wiki/graph chưa được bù bởi giảm chi phí mỗi truy vấn, nên chỉ nên xây index nếu có lợi ích khác hoặc lượng truy vấn lớn hơn và được đo lại. Kết quả nên xem là chỉ dấu ban đầu vì bộ câu hỏi nhỏ và judge dùng cùng model với generator.
