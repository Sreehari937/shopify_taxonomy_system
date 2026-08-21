# Shopify Product Taxonomy Classification System

An end-to-end **AI-powered Shopify product taxonomy classification system** that combines NLP, semantic embeddings, image understanding, taxonomy-aware candidate retrieval, confidence scoring, and human-in-the-loop review.

The system is designed to classify large product catalogs into a structured Shopify-style taxonomy while supporting products **with or without images**, incomplete product data, batch processing, alternative category suggestions, and manual review.

## System Architecture

The overall workflow is:

**Product Input → Data Cleaning → Feature Engineering → Candidate Retrieval → Similarity & Signals → Hybrid Scoring → Category Selection → Attribute Extraction → Confidence Scoring → Decision → Database Storage → Human Review**

![Shopify Product Taxonomy Classification System](architecture.png)

> The architecture covers hybrid AI/NLP classification, image understanding, taxonomy-aware retrieval, batch processing, evaluation, error handling, and human-in-the-loop approval.

---

## Key Features

* **Hybrid product classification**

  * Lexical similarity
  * Semantic similarity
  * Head-noun similarity
  * Category and domain signals
  * Image similarity

* **Semantic understanding**

  * Hugging Face Transformers
  * `sentence-transformers/all-MiniLM-L6-v2`
  * Semantic embeddings with local embedding caching

* **Image understanding**

  * ResNet / ViT-compatible vision models
  * PyTorch
  * Torchvision
  * Image classification when product images are available

* **Shopify taxonomy-aware retrieval**

  * Parent category
  * Child category
  * Category path
  * Category level
  * Domain rules
  * Candidate-space reduction

* **Attribute and attribute-value extraction**

  * Category-specific attributes
  * Product title
  * Description
  * Product type
  * Brand
  * Image and metadata

* **Confidence scoring**

  * Top classification score
  * Top-1 vs Top-2 score difference
  * Model agreement
  * Data availability
  * Attribute consistency
  * Image agreement
  * Category-level consistency

* **Human-in-the-loop workflow**

  * Automatic classification for high-confidence products
  * Review recommendations for medium-confidence products
  * Manual review for low-confidence products
  * Approve, reject, edit, reclassify, and rerun classification

* **Alternative category suggestions**

  * Best category
  * Top-N alternative categories
  * Category confidence scores

* **Batch processing**

  * Django API
  * Celery workers
  * Redis task queue
  * Retry mechanism
  * Failure isolation
  * Progress tracking
  * Resume capability
  * Rate limiting

* **Evaluation and regression testing**

  * Top-1 accuracy
  * Top-3 accuracy
  * Precision / Recall / F1
  * Confusion matrix
  * Coverage
  * Review rate
  * Auto-classification accuracy
  * Regression testing after changes

---

## End-to-End Workflow

### 1. Input Data

The system accepts product information such as:

* Product title
* Description
* Product type
* Brand
* Image URL
* Other product metadata

The classifier is designed to handle:

* Products with images
* Products without images
* Missing data
* Incomplete data

### 2. Data Cleaning & Normalization

Input data is normalized before classification.

Processing includes:

* Lowercasing
* HTML removal
* Punctuation normalization
* Duplicate removal
* Missing-value handling
* Text standardization
* Brand normalization
* Unit normalization
* Abbreviation handling

### 3. Feature Engineering

Multiple feature representations are generated.

#### Text Features

TF-IDF features are generated using scikit-learn for lexical matching.

#### Semantic Embeddings

Transformer-based sentence embeddings are generated using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

Embeddings can be cached locally to avoid unnecessary recomputation.

#### Image Features

When an image is available, computer-vision models can contribute image-based signals using PyTorch and Torchvision.

### 4. Category Candidate Retrieval

Instead of comparing every product against every taxonomy category, the system reduces the search space using the Shopify taxonomy hierarchy.

Candidate retrieval considers:

* Parent category
* Child category
* Category path
* Category level
* Domain rules

### 5. Similarity & Classification Signals

Multiple independent signals contribute to classification:

* Lexical similarity
* Semantic similarity
* Head-noun similarity
* Category/domain signals
* Brand/product-type signals
* Image similarity

### 6. Hybrid Score Calculation

The individual signals are combined into a hybrid classification score.

Conceptually:

```text
Hybrid Score =
    W1 × Lexical Score
  + W2 × Semantic Score
  + W3 × Head-Noun Score
  + W4 × Category Score
  + W5 × Domain Score
  + W6 × Image Score
```

The weights can be tuned according to the classification strategy and available data.

### 7. Category Selection & Alternatives

The classifier returns:

* Best category
* Top-N alternative categories
* Category scores

Example:

```text
Best Category: Category A

Alternatives:
1. Category A — 0.71
2. Category B — 0.64
3. Category C — 0.48
```

### 8. Attribute & Attribute-Value Extraction

After category selection, the system extracts category-specific product attributes.

For example, for shoes:

```text
Color: Black
Size: 10
Material: Leather
Gender: Men
```

Attributes can be extracted from:

* Title
* Description
* Product type
* Brand
* Image
* Metadata

### 9. Confidence Score

The final confidence score considers multiple factors:

* Top classification score
* Difference between Top-1 and Top-2
* Model agreement
* Data availability
* Attribute consistency
* Image agreement
* Category-level consistency

Classification can then be grouped into:

```text
HIGH    → Auto Classification
MEDIUM  → Review Recommended
LOW     → Needs Review
```

### 10. Decision Layer

The confidence score determines the next action:

| Confidence | Decision            |
| ---------- | ------------------- |
| High       | Auto classification |
| Medium     | Review recommended  |
| Low        | Needs human review  |

This prevents low-confidence predictions from being silently accepted.

### 11. Database Storage

The application stores classification and processing information in the database.

Core entities include:

* Products
* Taxonomy categories
* Product classifications
* Category suggestions
* Product attributes
* Processing jobs
* Processing status / logs

MariaDB can be used for production-oriented deployments, while SQLite provides a simple local development setup.

### 12. Human Review & Approval

A review interface allows users to:

* Approve classification
* Edit attributes
* Change category
* Reject classification
* Rerun classification

This creates a human-in-the-loop feedback mechanism for uncertain predictions.

---

# Batch Processing Architecture

The system supports asynchronous batch processing using Django, Celery, and Redis.

```text
Import / API
     ↓
Django API
     ↓
Celery + Redis
     ↓
Worker 1 ── Product Batch
Worker 2 ── Product Batch
Worker N ── Product Batch
     ↓
Update Status & Store Result
```

### Batch Processing Features

* Batch processing
* Asynchronous workers
* Retry mechanism
* Failure isolation
* Progress tracking
* Resume capability
* Idempotent processing
* Rate limiting

This architecture allows large product catalogs to be processed without blocking API requests.

---

# Error Handling

The processing pipeline is designed to continue when individual products fail.

Potential failure cases include:

* Invalid image URL
* Image download failure
* API timeout
* Embedding failure
* Missing data
* Invalid data
* Unexpected processing errors

Failures are logged and associated with the relevant processing item so the overall batch does not need to stop.

---

# API & Integration

The backend is implemented using Django and Django REST Framework.

The API supports operations such as:

* Import products
* Get classification results
* Approve classification
* Update classification
* Reclassify products
* Get processing job status
* Get review items

Example API workflow:

```text
Product Import
      ↓
Classification Job
      ↓
Processing
      ↓
Classification Result
      ↓
Confidence Evaluation
      ↓
Auto Approval / Human Review
```

---

# Evaluation & Testing

The project includes evaluation scripts and regression tests for measuring classification quality.

Evaluation metrics include:

* Top-1 accuracy
* Top-3 accuracy
* Precision
* Recall
* F1 score
* Confusion matrix
* Coverage
* Review rate
* Auto-classification accuracy

Regression testing is used after significant changes to ensure existing classification behavior does not unexpectedly degrade.

---

# Technology Stack

| Area                | Technologies              |
| ------------------- | ------------------------- |
| Language            | Python                    |
| Backend             | Django                    |
| API                 | Django REST Framework     |
| Database            | MariaDB / SQLite          |
| NLP                 | Hugging Face Transformers |
| Semantic Embeddings | Sentence Transformers     |
| Text Features       | scikit-learn              |
| Image Processing    | PyTorch, Torchvision      |
| Task Queue          | Celery                    |
| Cache / Broker      | Redis                     |
| Frontend            | HTML, CSS, JavaScript     |
| Containerization    | Docker                    |
| Version Control     | Git / GitHub              |

---

# Project Structure

```text
shopify_taxonomy_system/
│
├── config/
│   ├── settings.py
│   ├── urls.py
│   ├── celery.py
│   └── wsgi.py
│
├── taxonomy/
│   ├── classification/
│   │   ├── classifier.py
│   │   ├── embedder.py
│   │   ├── clip_embedder.py
│   │   ├── image_handler.py
│   │   └── image_index.py
│   │
│   ├── management/
│   │   └── commands/
│   │
│   ├── migrations/
│   ├── templates/
│   ├── models.py
│   ├── serializers.py
│   ├── tasks.py
│   ├── views.py
│   └── urls.py
│
├── prototype/
│   ├── run_prototype.py
│   ├── run_full_evaluation_semantic.py
│   ├── test_hybrid_classifier.py
│   ├── test_image_classification.py
│   └── test_regression_suite.py
│
├── evaluation/
│   ├── run_full_baseline_comparison.py
│   ├── metrics.json
│   ├── report.md
│   └── comparison results
│
├── data/
│   └── taxonomy data
│
├── manage.py
├── requirements.txt
├── README.md
└── ANSWERS.md
```

---

# Local Setup

## 1. Clone the repository

```bash
git clone https://github.com/Sreehari937/shopify_taxonomy_system.git
cd shopify_taxonomy_system
```

## 2. Create a virtual environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Configure environment variables

The application reads sensitive configuration from environment variables rather than hard-coding production credentials.

Examples:

```text
DJANGO_SECRET_KEY
DJANGO_DEBUG
DJANGO_ALLOWED_HOSTS
DB_ENGINE
DB_NAME
DB_USER
DB_PASSWORD
DB_HOST
DB_PORT
CELERY_BROKER_URL
CELERY_RESULT_BACKEND
```

For local development, SQLite can be used without additional database configuration.

## 5. Run migrations

```bash
python manage.py migrate
```

## 6. Start Django

```bash
python manage.py runserver
```

---

# Celery / Redis

For asynchronous batch processing, start Redis and Celery workers.

Example:

```bash
celery -A config worker --loglevel=info
```

Redis is used as the message broker and result backend.

---

# Design Principles

The system is built around several principles:

### Taxonomy-aware classification

The classifier uses the taxonomy hierarchy to reduce the candidate search space instead of treating every category as an unrelated label.

### Multi-signal decision making

Classification does not rely on a single similarity metric. Text, semantic, category, domain, brand, product-type, and image signals can contribute to the final score.

### Confidence-aware automation

High-confidence predictions can be automated while uncertain predictions are routed to human review.

### Resilient batch processing

Individual failures should not stop an entire catalog processing job.

### Human-in-the-loop

Human review provides a safety layer for ambiguous products and supports corrections to classifications and attributes.

### Evaluation-driven development

Classification changes are evaluated through metrics and regression tests before being treated as improvements.

---

# Scalability

The architecture is designed for catalogs containing **10,000+ products** and supports:

* Batch processing
* Asynchronous workers
* Embedding caching
* Candidate reduction using taxonomy hierarchy
* Concurrent processing
* Database indexing and optimization
* Retry and resume capabilities

The architecture can be extended horizontally by increasing the number of Celery workers.

---

# Future Improvements

Potential extensions include:

* Improved multimodal embedding models
* Active learning from human corrections
* Automatic weight optimization
* Feedback-driven confidence calibration
* Distributed vector search
* Advanced image-text fusion
* Model monitoring
* Production observability with Prometheus/Grafana
* Cloud object storage for product images
* Automated CI/CD pipelines

---

# Project Status

This project is an end-to-end prototype / production-shaped implementation demonstrating:

* Hybrid NLP classification
* Semantic similarity
* Image-assisted classification
* Shopify taxonomy-aware candidate retrieval
* Attribute extraction
* Confidence-based decisions
* Human review
* Batch processing
* Evaluation and regression testing
* Django REST API integration

---

## License

Add the appropriate license before distributing this project publicly.

---

## Author

**Sreehari**

GitHub:
https://github.com/Sreehari937
