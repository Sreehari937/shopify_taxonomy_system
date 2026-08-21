# Shopify Product Taxonomy Classifier

Production-shaped Django/Celery application that classifies a product
catalogue against the Shopify Product Taxonomy, plus a standalone prototype
that runs the same core logic against the real supplied `Product_List.xlsx`
and the real Shopify taxonomy (no Django/MariaDB/Celery required to try it).

## Contents

```
shopify_classifier/
├── ANSWERS.md                     <- written answers to all 15 assignment questions
├── requirements.txt
├── manage.py
├── config/                        <- Django settings, urls, celery app
├── taxonomy/                      <- the Django app
│   ├── models.py                  <- full schema (Q5, Q9)
│   ├── tasks.py                   <- Celery batch pipeline, checkpointing (Q4, Q10, Q11)
│   ├── views.py / serializers.py / urls.py   <- DRF API (Q9)
│   ├── admin.py
│   ├── classification/            <- framework-agnostic classification core
│   │   ├── embedder.py            <- pluggable TF-IDF (offline) / sentence-transformers (prod)
│   │   ├── classifier.py          <- matching, confidence scoring, attribute extraction (Q1, Q6, Q7)
│   │   └── image_handler.py       <- resilient image fetch/validate/embed (Q3, Q8)
│   └── management/commands/
│       └── load_taxonomy.py       <- idempotent Shopify taxonomy importer
├── data/
│   ├── categories_trimmed.json    <- real Shopify taxonomy (14,606 categories)
│   └── attributes_trimmed.json    <- real Shopify taxonomy (8,240 attributes)
├── prototype/
│   └── run_prototype.py           <- standalone runnable demo (Q15)
└── results_full.csv               <- actual output of the demo run described in ANSWERS.md §15
```

## Quickstart — Django app (requires MariaDB + Redis)

```bash
pip install -r requirements.txt
export DB_NAME=shopify_classifier DB_USER=... DB_PASSWORD=... DB_HOST=127.0.0.1
python manage.py migrate
python manage.py load_taxonomy --categories data/categories_trimmed.json --attributes data/attributes_trimmed.json

# in separate terminals:
python manage.py runserver
celery -A config worker -l info -Q classification,orchestration --concurrency=8

# then:
curl -F "file=@Product_List.csv" http://localhost:8000/api/uploads/
curl "http://localhost:8000/api/products/?status=NEEDS_REVIEW"
```

## Quickstart — standalone prototype (no infra required)

```bash
cd prototype
python run_prototype.py \
    --products /path/to/Product_List.xlsx \
    --categories ../data/categories_trimmed.json \
    --attributes ../data/attributes_trimmed.json \
    --workers 6 \
    --out results.csv
```

Add `--semantic` to use the hybrid semantic+lexical classifier (requires
`pip install sentence-transformers` and internet access to huggingface.co
on first run; downloads ~90MB once, cached afterward). Add `--no-fixes` to
reproduce the original TF-IDF-only baseline for A/B comparison. Add
`--offset N` to skip the first N rows (useful for chunking a very large
catalogue on a slow/single-core machine).

## Running the automated test suite

```bash
pip install pytest
cd prototype
pytest test_regression_suite.py -v
```

20 tests covering: successful classifications, known collision fixes,
missing/empty product data, NEEDS_REVIEW decision logic, semantic-backend
fallback behavior, and embedding disk-cache correctness. No internet
required -- everything either uses TF-IDF directly or exercises the
`HybridEmbedder` fallback path.

## Running the full-catalogue evaluation

```bash
cd prototype

# Approach A + B (original TF-IDF vs improved lexical) -- works offline
python run_full_baseline_comparison.py ../../Product_List.xlsx
# writes ../evaluation/baseline_results.csv, ../evaluation/metrics.json

# Approach C (hybrid semantic) -- requires internet access to huggingface.co
pip install sentence-transformers
python run_full_evaluation_semantic.py ../../Product_List.xlsx --sweep
# writes ../evaluation/hybrid_results.csv, weight_sweep.csv, metrics_semantic.json
```

See `evaluation/report.md` for the full measured results, including honest
"NOT MEASURABLE" / "NOT RUN" labels wherever a number wasn't actually
computed (no fabricated metrics).

## Environment

- Python 3.10+ (tested on 3.12 and 3.14)
- Windows, Linux, and Mac all supported; the prototype has no OS-specific code
- Model cache location: `~/.cache/huggingface` (Linux/Mac) or
  `%USERPROFILE%\.cache\huggingface` (Windows) for the sentence-transformers
  model; `taxonomy/classification/.embedding_cache/` (relative to the repo)
  for cached category embeddings

## Start here

Read `ANSWERS.md` — it walks through the design rationale for every part of
this system, question by question, and points to the exact file/function
that implements each answer.
