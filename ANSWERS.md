# Shopify Taxonomy Classifier — Design Answers

This document answers the 15 questions from the assignment. The accompanying
`shopify_classifier/` folder is a working Django/Celery project implementing
the design described here, plus a standalone prototype
(`prototype/run_prototype.py`) that runs the same core classification logic
against the real supplied `Product_List.xlsx` and the real Shopify Product
Taxonomy (fetched live from `github.com/Shopify/product-taxonomy`).

---

## 1. Approach to identifying category, attributes, and attribute values

**Approach: retrieval over a vector index, not a trained classifier.**

The Shopify taxonomy has ~14,600 categories and ~8,200 attributes, and that
set changes as Shopify ships new taxonomy versions. Training a supervised
classifier (e.g. a fine-tuned BERT with a 14,600-way softmax head) would need
tens of thousands of labelled examples per version and would need retraining
every time Shopify updates the taxonomy. Instead:

1. Every taxonomy category is embedded once, from its name + full breadcrumb
   (`"Bird Cage Accessories" → "Animals & Pet Supplies > Pet Supplies > Bird
   Supplies > Bird Cage Accessories"`), into a shared vector space.
2. Each product's title + description + bullets + product type + brand +
   materials is normalized into one text document and embedded into the same
   space.
3. Cosine similarity ranks every category against the product; the top-K
   ranked list becomes the candidate set.
4. Attribute values are then extracted **only from the winning category's
   allowed attribute list** (Shopify tells us "Sofas" allows Color, Material,
   Upholstery Fabric, etc.) by keyword/substring matching against the
   product's text — this keeps attribute extraction fast, precise, and
   auditable, since we're matching against a few dozen known-valid values,
   not guessing from the full 8,200-attribute universe.

**Why this over alternatives:**
- *Zero-shot / retrieval* generalizes to new categories the moment Shopify
  publishes them (just re-embed and re-index); a supervised classifier
  would need retraining and relabelling.
- *LLM-per-product classification* (send title+description to an LLM,
  ask "which of these 14,600 categories fits") is accurate but doesn't scale
  economically or latency-wise to 10,000+ products, and full category lists
  don't fit context windows — it's more realistically used as a *re-ranker*
  over the retrieval shortlist (candidate for a v2 enhancement), not the
  primary matcher.
- *Rules/keyword lookup tables* are brittle and require someone to
  hand-maintain 14,600 mapping rules.

**Embedding backend — two tiers, same interface** (`taxonomy/classification/embedder.py`):
- **Prototype / offline default:** TF-IDF (word n-grams + char n-grams),
  scikit-learn. No model download, runs anywhere, and is a genuinely
  reasonable baseline because taxonomy and product strings are short,
  keyword-dense phrases rather than prose — exactly where classic
  bag-of-n-grams is strong on precision.
- **Recommended production backend:** a sentence-embedding model
  (`sentence-transformers/all-MiniLM-L6-v2`, or a domain fine-tune) for
  semantic matching, so "Chesterfield settee" still matches "Sofas and
  Armchairs" without sharing any literal words. Swapping backends is a
  one-line change (`CategoryIndex(embedder=SentenceTransformerEmbedder())`);
  everything downstream (matching, scoring, review logic) is unchanged.

I ran the actual prototype against your product list to be transparent about
where the TF-IDF baseline lands: on a stratified 776-product sample, it
auto-classified ~19% at ≥55% confidence with a clear margin, and correctly
routed the rest to manual review rather than guessing. Where it fails, it
mostly fails on genuine lexical ambiguity (e.g. "wall mount office desk"
partially matching "wall mount fans" on the shared phrase "wall mount") —
exactly the class of error a semantic embedding model is built to fix. See
`prototype/results_full.csv` for the raw run.

---

## 2. Product with a title but no description and no image

Handled explicitly in `classifier.has_usable_text()` and
`tasks._run_classification()`:

1. If *any* text exists (title, description, or product type), classify on
   whatever is present — a title alone ("Empress Bonded Leather Sofa") is
   often enough signal.
2. If there's no usable text at all *and* no image, the product is not
   guessed at — it's routed straight to `NEEDS_REVIEW` with a clear reason
   string ("No usable title/description/product_type and no image
   available."), rather than being silently mis-classified or crashing the
   pipeline.
3. If a title exists but is very short/generic, the resulting top match will
   typically have a lower confidence and/or a small margin over the
   runner-up, which `decide_status()` already routes to review — the same
   mechanism handles "sparse text" gracefully without special-casing it.

---

## 3. Using product images to improve classification

Two complementary uses, both designed to degrade gracefully:

- **Primary signal when text is missing or weak**, described above.
- **Secondary signal blended with text** even when text exists, since
  photos sometimes disambiguate what text alone can't (a "bench" in text
  could be a shoe bench, a piano bench, or a dining bench; the photo settles
  it). `combine_text_and_image()` blends a text confidence and an image
  confidence with a configurable weight (default 35% image / 65% text —
  text is generally more reliable for exact taxonomy wording, images are
  better for disambiguation).

**Implementation path** (`taxonomy/classification/image_handler.py`):
download → validate it's actually a decodable image (Pillow `.verify()`) →
embed with a vision-language model. The recommended production model is
**CLIP** (or a similar joint text/image embedding model), because it lets
category names be embedded with CLIP's own text tower and compared directly
against the image embedding in the same space — no separate image-classifier
training pipeline needed. This mirrors the text approach: retrieval, not a
trained classifier.

This part of the pipeline could not be exercised end-to-end in this sandboxed
environment (CLIP/vision model weights are hosted on huggingface.co, which
this environment cannot reach), so `embed_image()` is implemented with the
real function signature, the real call site wired in, and returns `None`
(i.e., "no image signal") — which is also exactly the correct behavior for a
genuinely broken image, so the resilience path and the "model not available"
path are identical by design.

---

## 4. Processing 10,000+ products efficiently — batch/background design

- **Async by default.** The upload API endpoint never classifies inline; it
  parses the file into `Product` rows and returns immediately, then
  `dispatch_batch` (Celery) takes over.
- **Checkpoint rows first, work second.** `dispatch_batch` creates one
  `BatchItem` row per product *before* any classification runs. This table
  is the single source of truth for "what's left to do" (see Q11).
- **Chunked fan-out**, not one task per product. Products are grouped into
  chunks of 25 (`CHUNK_SIZE`) and each chunk is one Celery task. This keeps
  Celery's per-task overhead (broker round-trip, task bookkeeping) from
  dominating runtime at 10,000+ items, while keeping the blast radius of a
  crashed task small (25 items, not 10,000).
- **Warm, shared category index.** The ~14,600-category vector index is
  built once per worker *process* (module-level cache in `tasks.py`), not
  once per product or per task — rebuilding it per-product would be the
  single biggest avoidable cost in the whole pipeline.
- **Horizontal scaling.** Since chunks are independent Celery tasks, adding
  worker processes/machines linearly increases throughput; `--concurrency=8`
  per worker node is a reasonable starting point for a CPU-bound TF-IDF
  workload, higher for I/O-bound image fetching.
- **Separate queues** for orchestration (`dispatch_batch`, `resume_batch`)
  vs. classification (`classify_chunk`), so a backlog of classification work
  never delays the lightweight dispatch/resume control-plane tasks.

---

## 5. Storing the Shopify taxonomy and category hierarchy

`Category` (see `taxonomy/models.py`) combines two representations,
deliberately, because each is optimal for a different query pattern:

- **`parent` foreign key** — cheap "direct children of X" queries, clean
  referential integrity, and the natural fit for Django admin / recursive
  UI rendering.
- **`path` materialized path** (e.g. `"ap/ap-2/ap-2-1/ap-2-1-1"`, built from
  Shopify's own gid suffixes) — cheap "all descendants of X" or "all
  ancestors of X" with a single indexed `path__startswith` / path-membership
  query, no recursive CTEs. MariaDB's recursive CTE support is
  version-dependent and awkward from the Django ORM either way, so avoiding
  the need for one keeps queries portable and fast at 14,600+ rows.
- **`level`** mirrors Shopify's own 0-based depth, avoiding recomputation.
- **`search_text`** is precomputed at import time (name + breadcrumb,
  lower-cased) so the vector index can be built with a single query, not
  N queries walking the tree.

Attributes are modelled as their own global tables (`Attribute`,
`AttributeValue`) with a `CategoryAttribute` through-table, because Shopify
re-uses the same attribute (e.g. "Color") across hundreds of categories —
storing attribute definitions per-category would duplicate ~8,200 attribute
rows across 14,600 categories for no benefit.

Import is idempotent (`load_taxonomy` management command, keyed on
`shopify_gid` via `update_or_create`), so re-running it after Shopify ships a
new taxonomy version just upserts the diff instead of requiring a wipe/reload.

---

## 6. Calculating the confidence score

Three layers, from raw signal to final number (`classifier.py`):

1. **Raw similarity** — cosine similarity between the product's vector and a
   category's vector. This is *not* itself a good confidence score: cosine
   similarity on short-text vectors is not well-calibrated (a genuinely
   correct match might score 0.35, not 0.9).
2. **Calibration curve** (`score_to_confidence`) — maps raw similarity onto a
   0–100 scale with a mild power curve (`clipped ** 0.6`) that lifts
   mid-range scores rather than a flat linear rescale, so a "decent but not
   perfect" match doesn't read as near-zero. **This is hand-tuned in the
   prototype and should be *fit* in production**: label a few hundred
   products with ground-truth categories, record the raw similarity the
   matcher assigned to the correct answer, and fit an isotonic regression
   or Platt scaling curve from raw similarity → P(correct). That turns
   "confidence" into an actual calibrated probability instead of a
   monotonic-but-arbitrary score.
3. **Text/image blend** (`combine_text_and_image`) — when both signals
   exist, blend them (see Q3) before this becomes the number stored on
   `ClassificationResult.confidence`.

Critically, confidence is not just "how high is the top score" —
`decide_status()` also considers the **margin** between the 1st and 2nd
ranked category (see Q7). A top score of 60 with a runner-up at 58 is a
worse signal than a top score of 60 with a runner-up at 30, even though the
raw top score is identical.

---

## 7. When the system can't confidently identify a single category

Two distinct failure shapes, handled differently (`decide_status`):

- **Genuinely low signal** (best match confidence below `CONFIDENCE_REVIEW_FLOOR`,
  default 30): mark `NEEDS_REVIEW`, present the top-K alternatives so a
  human reviewer isn't starting from zero.
- **Ambiguous, not low** (best match clears the auto-accept bar, but the
  runner-up is within `MIN_SCORE_GAP_FOR_AUTO_ACCEPT`, default 8 points):
  also `NEEDS_REVIEW`, with a distinct reason string ("top two categories
  within N confidence points") — this is the "Sofas vs Sofa Beds" case,
  where auto-accepting the nominal #1 result would silently produce wrong
  answers at a rate matching how often #2 was actually correct.

In both cases the top-5 alternatives are persisted (`ClassificationAlternative`)
so the reviewer's job is "pick from a shortlist," not "search 14,600
categories from scratch."

---

## 8. Handling a broken/inaccessible image without stopping the batch

`image_handler.fetch_image()` treats every failure mode as a typed, returned
result rather than an exception:

- Network timeout / connection error → `UNREACHABLE`
- Non-200 HTTP status → `UNREACHABLE`
- Wrong/unexpected content-type → `INVALID`
- Oversized download (>10MB cap, checked while streaming, not after
  buffering the whole file) → `INVALID`
- Downloaded bytes that fail Pillow's `.verify()` decode check (truncated,
  corrupt, or not actually an image despite the URL/content-type) → `INVALID`

None of these raise. The caller (`tasks._try_image_signal`) catches the
per-image result, records it on that specific `ProductImage` row
(`fetch_status`, `fetch_error`), and **moves on to the product's next image**
if there is one, or falls back to text-only classification if there isn't.
A broken image never propagates past the single `ProductImage` row it
belongs to — it cannot fail the product, the chunk, or the batch.

---

## 9. API and database structure

**Database:** see `taxonomy/models.py` and the diagram/summary in Q5. Full
model list: `Category`, `Attribute`, `AttributeValue`, `CategoryAttribute`
(taxonomy reference data) · `UploadBatch`, `Product`, `ProductImage`
(catalogue data) · `ClassificationResult`, `ClassificationAlternative`,
`ClassificationAttributeValue` (results) · `BatchJob`, `BatchItem`
(checkpoint/progress tracking).

**API** (`taxonomy/urls.py`, DRF):

| Endpoint | Purpose |
|---|---|
| `POST /api/uploads/` | Upload a CSV/XLSX catalogue; creates `Product`/`ProductImage` rows and kicks off async classification |
| `GET /api/uploads/{id}/job/` | Poll the latest `BatchJob` progress for an upload |
| `POST /api/uploads/{id}/resume/` | Manually trigger crash-recovery resume |
| `GET /api/products/` | Paginated, filterable list — `?status=NEEDS_REVIEW`, `?min_confidence=`, `?max_confidence=`, `?category=`, `?q=` (search by title/sku/brand) |
| `GET /api/products/{id}/` | Full detail: images, classification, alternatives, detected attributes |
| `POST /api/products/{id}/review/` | Approve, reject, or override (`category_id`) a classification |
| `POST /api/products/{id}/reclassify/` | Re-run classification for one product on demand |

Design choices: pagination is mandatory on the list endpoint (never dump
10,000 rows in one response); filtering is done at the DB layer via
`django-filter`/query params, not client-side; review actions write directly
to `ClassificationResult` and stamp `reviewed_by`/`reviewed_at` for audit.

---

## 10. Optimizing processing time (10,000 products × ~2s/external call)

At a naive 2 seconds/product **serially**, 10,000 products is ~5.5 hours —
unacceptable. Layered optimizations, roughly in order of impact:

1. **Parallelize.** This is the single biggest lever: 2 seconds/call is
   almost entirely *wait time* (network I/O), not CPU time, so it
   parallelizes near-linearly. With `--concurrency=20` Celery workers across
   a few nodes, wall-clock time drops from ~5.5 hours toward ~15–20 minutes,
   bounded by the external API's own rate limits rather than by us.
2. **Batch the external calls where the API supports it.** Many embedding
   and LLM APIs accept a list of inputs per request (e.g. 20–100
   texts/images per call). If the "external AI/API request" in question
   supports batching, 10,000 products becomes 100–500 requests, not 10,000 —
   this is a bigger win than concurrency alone and should be checked first.
3. **Avoid the external call entirely where possible.** The taxonomy-matching
   step in this design is a local vector index lookup (no external call at
   all in the TF-IDF baseline; a local sentence-transformers model in the
   embedding-based upgrade) — the *only* per-product external calls in this
   architecture are image downloads, which are also independently
   parallelizable and cacheable.
4. **Cache and dedupe.** Real catalogues have huge duplication (in the
   supplied sample, 5,000 rows collapse to ~2,470 unique products once you
   dedupe color/size variants by model number) — classify the unique base
   product once and copy the result to its variants instead of re-running
   the full pipeline per SKU.
5. **Rate-limit deliberately, not accidentally.** Concurrency should be
   tuned to the external API's actual rate limit (`CELERY_TASK_ANNOTATIONS`
   rate_limit in `settings.py`) so we saturate it without tripping 429s and
   burning retry budget.

---

## 11. Resuming after failure at 6,000/10,000 without restarting

This is what `BatchJob`/`BatchItem` exist for (see `taxonomy/models.py` and
`taxonomy/tasks.py`):

1. At batch start, **every** product gets a `BatchItem` row with
   `status=PENDING` — before any classification work happens. This table,
   not "how far did we get," is the source of truth for progress.
2. As chunks are processed, each item moves `PENDING → PROCESSING → DONE`
   (or `FAILED` after `MAX_RETRIES_PER_ITEM` exhausted). Chunk processing
   updates one item at a time, so even a mid-chunk crash leaves an accurate
   picture of exactly which of the 25 items in that chunk finished.
3. `resume_batch(batch_job_id)` simply re-queries for items still in
   `PENDING`/`PROCESSING` and re-dispatches only those. If 6,000/10,000 are
   `DONE`, this call touches only the remaining 4,000 — no re-processing,
   no duplicate classification, no restart from zero.
4. This is also why `classify_one_product`'s persistence step is
   `update_or_create` on `ClassificationResult`, not `create` — reprocessing
   an already-done product (e.g. if resume is called twice, or a chunk is
   redelivered by Celery after `acks_late`) is a safe overwrite, not a
   duplicate-row error.
5. At the infrastructure level, `acks_late=True` + `worker_prefetch_multiplier=1`
   (in `config/celery.py`) means a task is only removed from the Redis queue
   after it actually completes — if a worker process is killed mid-chunk,
   Redis redelivers that chunk to another worker automatically, and the
   per-item status checks above make that redelivery idempotent rather than
   duplicative.

---

## 12. Technology choices and why

| Choice | Why |
|---|---|
| **Django + DRF** | Batteries-included ORM/migrations for a schema this relational (categories, attributes, results, batches all cross-reference each other); DRF gives filtering/pagination/serialization for free instead of hand-rolling a JSON API. |
| **MariaDB** | Specified as preferred; a normal relational engine is the right fit here — the data is inherently relational (FKs everywhere), not document-shaped, and MariaDB's `LIKE`-based prefix queries handle the materialized-path lookups fine at this scale. |
| **Celery + Redis** | Mature, widely-deployed Python task queue with first-class retry/chunking/routing support; Redis as broker is simple to operate and fast enough for this workload (no need for RabbitMQ's extra delivery guarantees here). |
| **scikit-learn (TF-IDF)** | Zero external dependencies, no model download, fast to build/query at 14,600 categories — the right default for a prototype and a legitimate lightweight production option for cost-sensitive deployments. |
| **sentence-transformers (recommended production upgrade)** | Semantic matching without needing exact vocabulary overlap; open-weight models run on CPU or a single small GPU, avoiding per-call cost/latency of a hosted embeddings API at 10,000+ product scale. |
| **Pillow** | Standard, dependency-light image decode/validation. |
| **requests** | Simple, well-understood HTTP client with the timeout/streaming controls needed for defensive image fetching. |

---

## 13. High-level architecture

```
                         ┌─────────────────────┐
                         │   React/HTML admin   │
                         │  (upload, review UI) │
                         └──────────┬───────────┘
                                    │ REST (DRF)
                         ┌──────────▼───────────┐
                         │   Django API layer    │
                         │ uploads / products /  │
                         │ review / reclassify   │
                         └──────────┬───────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              │                     │                      │
   ┌──────────▼─────────┐  ┌────────▼────────┐   ┌─────────▼─────────┐
   │      MariaDB         │  │  Redis (broker)  │   │  Celery workers    │
   │ Category/Attribute/  │  │  + result store   │   │  (orchestration +  │
   │ Product/Classification│ │                    │   │   classification    │
   │ /BatchJob/BatchItem   │  │                    │   │   queues)           │
   └──────────┬─────────┘  └────────┬────────┘   └─────────┬─────────┘
              │                     │                      │
              │            dispatch_batch / resume_batch    │
              │◄────────────────────┴──────────────────────┘
              │
              │            classify_chunk (25 products/task)
              │◄───── per product: build text → query CategoryIndex
              │       (in-memory TF-IDF / sentence-transformer index,
              │        built once per worker process) → confidence
              │        scoring → attribute extraction → optional image
              │        fetch/embed (image_handler.py, all failures
              │        caught, degrade to text-only) → persist
              │        ClassificationResult + Alternatives + Attributes
              ▼
     Shopify Product Taxonomy (categories.json / attributes.json)
     imported once via `load_taxonomy` management command
```

**Data flow for one upload:** CSV/XLSX → `CatalogueUploadView` parses rows
into `Product`/`ProductImage` (tolerant of missing columns) → `dispatch_batch`
creates `BatchJob` + one `BatchItem` per product → chunked `classify_chunk`
tasks run on Celery workers → each result is written to
`ClassificationResult` (+ alternatives, + attributes) → reviewers query/filter
via `GET /api/products/?status=NEEDS_REVIEW` and act via
`POST /api/products/{id}/review/`.

---

## 14. Development effort estimate

Assumptions: one mid/senior full-stack engineer, Django/DRF/Celery already
familiar, MariaDB and Redis provisioned (not self-managed infra setup),
scope matches this document (TF-IDF baseline shippable now, embedding/image
backends built but not fully productionized against a live vision model).
Estimate does **not** include ongoing model fine-tuning, load testing at true
10,000+ concurrent scale, or a polished custom frontend beyond a functional
review UI.

| Task | Hours |
|---|---|
| Taxonomy ingestion (`load_taxonomy` command, schema, materialized path) | 8 |
| Core models (`Product`, `ClassificationResult`, `BatchJob`/`BatchItem`, migrations) | 10 |
| Classification core (embedder interface, TF-IDF backend, matching, confidence calibration) | 16 |
| Attribute/value extraction | 8 |
| Image handling (fetch/validate/resilience; CLIP integration + testing) | 14 |
| Celery pipeline (chunking, checkpoint/resume, retries, error isolation) | 14 |
| DRF API (upload, list/filter, review, reclassify) + auth/permissions | 12 |
| Frontend review UI (list, filters, detail view, approve/reject) | 20 |
| Confidence calibration against a labelled validation set | 10 |
| Testing (unit tests for classifier logic, integration tests for the pipeline) | 14 |
| Deployment (Docker, MariaDB/Redis config, worker scaling, monitoring/logging) | 12 |
| Documentation + handover | 6 |
| **Total** | **~144 hours (≈ 3.5–4 weeks for one engineer)** |

**Major risks/dependencies:**
- **Taxonomy coverage gaps.** Real catalogues (especially niche verticals)
  will have products that genuinely don't map cleanly onto any Shopify
  category — the review queue needs to be a first-class workflow, not an
  edge case, or it becomes a bottleneck at scale.
- **Confidence calibration needs real labelled data.** The thresholds in
  this document are reasonable defaults, not measured — accuracy claims
  should be validated against a few hundred human-labelled products before
  trusting the auto-accept threshold in production.
- **Image model hosting/cost.** A production vision backend (CLIP or
  similar) needs GPU or efficient CPU inference at 10,000+ images; this is
  a meaningful infra decision (self-hosted vs. hosted API) not reflected in
  the hours above.
- **Taxonomy version drift.** Shopify updates the taxonomy periodically;
  re-importing is one command, but previously-classified products may need
  a bulk re-classification pass when category IDs are deprecated/renamed.

---

## 15. Practical prototype

See `prototype/run_prototype.py`. It reuses the exact classification core
(`taxonomy/classification/*`) that the Django/Celery app uses — not a
separate reimplementation — with `ProcessPoolExecutor` standing in for
Celery's worker pool and a DataFrame standing in for the DB, so the same
code exercised here drops into the real app unchanged.

**What it actually did, on your data:**
- Downloaded the live Shopify Product Taxonomy (14,606 categories, 8,240
  attributes) from `github.com/Shopify/product-taxonomy`.
- Loaded `Product_List.xlsx` (5,000 rows / ~2,470 unique products after
  dedup), tolerating whichever columns were present per the `COLUMN_MAP`.
- Ran a stratified 776-product sample across every `Product Category` in
  your file (Bathroom, Bar and Dining, Living Room, Outdoor Furniture,
  Lighting, Office Furniture, Bedroom) through the full pipeline: text
  normalization → category matching → confidence scoring → ambiguity
  detection → attribute extraction.
- Result: **147/776 (19%) auto-classified** at ≥55% confidence with a clear
  margin (mean confidence 64.1 among those); the remaining 629 were routed
  to `NEEDS_REVIEW` with a stated reason and up to 3 ranked alternatives
  each, rather than being guessed at.

Run it yourself:

```bash
cd shopify_classifier/prototype
pip install -r ../requirements.txt   # only pandas/scikit-learn/openpyxl needed for this script
python run_prototype.py \
    --products /path/to/Product_List.xlsx \
    --categories ../data/categories_trimmed.json \
    --attributes ../data/attributes_trimmed.json \
    --workers 6 \
    --out results.csv
```

`results_full.csv` in this submission is the actual output of that run —
every row includes the predicted category, confidence, status, reason,
top alternatives, and detected attribute/value pairs.
