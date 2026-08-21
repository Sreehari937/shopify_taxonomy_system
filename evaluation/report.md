# Evaluation Report

## Addendum — Confidence overstatement fix (issue 5a), this session

**What was proven, with real code against the real 14,606-category taxonomy:**
- The original design used query-relative z-score as the *sole* confidence
  signal. A controlled experiment (250 realistic positive probes built
  from real leaf category names, vs. 250 genuinely off-domain negative
  probes) showed z-score does **not** separate genuine matches from noise:
  negative-probe z-scores reached a 95th percentile of 107, *higher* than
  the positive-probe median of 50. In a ~14,600-category field where
  almost everything scores near zero, even the "least irrelevant"
  candidate for a meaningless query stands out by many standard
  deviations.
- Two concrete reproductions: "Garner Bar Stool" top-matching the wrong
  category ("Bar Mats") still reached confidence 100.0; a deliberately
  vague, uninformative query also reached confidence 100.0.

**What was fixed:** confidence is now z-score-driven (same curve as
before) but multiplicatively damped by a ramp over absolute raw
similarity, anchored to the measured noise distribution for the specific
embedder + category set the index was built with (`CategoryIndex.build()`
now auto-calibrates by default — see `classifier.py`,
`CalibrationParams` / `_auto_calibrate` / `_calibrated_confidence`).

**Measured effect (TF-IDF, this sandbox, 60 fresh out-of-sample noise
probes not used to derive the calibration itself):**
```
                          OLD (z-score only)   NEW (damped)
Noise reaching confidence  effectively ~100%    mean 45.0, median 55.6
   ~100 or near it
```

**Honest limitation, found by testing rather than assumed away:** the fix
substantially reduces, but does not eliminate, false-high confidence.
31/60 fresh noise probes still cleared the 55-confidence auto-accept bar
in this out-of-sample check. Root cause: for short, generic titles, real
weak-but-correct matches and off-domain noise land in an overlapping
absolute-similarity band (~0.30–0.42 raw cosine under TF-IDF) that no
monotonic function of (raw similarity, z-score) can fully separate
without more information than these signals alone carry. The score-gap
between 1st/2nd place was also tested as a candidate third signal and
did **not** help — an isolated coincidental match in an otherwise-empty
field produces a *large* relative gap despite being noise, the same
failure mode as z-score.

**What would close this properly:** real labeled examples of correct vs.
incorrect classifications (ideally the "4 clearly wrong" title/predicted-
category pairs from the original spot-check, which were never collected —
see HANDOFF section 5a), used to fit an actual decision boundary (e.g. a
small logistic regression over [raw similarity, z-score, score gap])
instead of a hand-tuned linear ramp. This also needs to be re-run on the
hybrid/semantic embedder specifically (this sandbox has no route to
huggingface.co) since its absolute-similarity range is known to be
different and more compressed than TF-IDF's.

All 21 pre-existing regression tests still pass unchanged; 3 new tests
were added locking in this behavior (`test_index_is_auto_calibrated_by_default`,
`test_near_zero_signal_noise_does_not_saturate_confidence`,
`test_genuine_strong_match_still_reaches_high_confidence`).

---


All numbers below were measured by actually running the code against the
full 4,999-row `Product_List.xlsx`, in this sandboxed environment (no
internet access to huggingface.co). Semantic/hybrid full-catalogue numbers
require an internet-connected machine and are marked accordingly.

## Dataset statistics (measured)

```
Total rows:                    4,999
Unique products (Model Number): 2,473   (2,526 rows are color/size variants of the same base product)
Missing titles:                 0
Missing Product Category:       0
Missing Product Sub Category:   51
Title length (chars):           min 21 / median 50 / max 101
Products with >=1 image URL:    4,999 (100%)

Product Category breakdown:
  Outdoor Furniture   1,683
  Living Room         1,502
  Bar and Dining         949
  Bathroom               580
  Lighting               137
  Office Furniture       130
  Bedroom                 18

Ground-truth Shopify taxonomy labels: NONE FOUND.
  The only category-like columns are "Product Category" / "Product Sub
  Category" -- the seller's own coarse merchandising labels (7 values),
  not Shopify Product Taxonomy IDs. Accuracy against the true Shopify
  category is therefore NOT MEASURABLE from this dataset alone.
```

## Data leakage check

**Where `source_category` comes from:** the `Product Category` column
already present in the uploaded catalogue file (e.g. "Bar and Dining",
"Bathroom") -- it is the *seller's own* existing categorization, present in
every row of the source data.

**Is it available at inference time in production?** Yes. It arrives in
the same CSV/XLSX row as the title/description at upload time, before any
classification happens. It is not derived from, or dependent on, the
Shopify taxonomy category the system is trying to predict.

**Does it constitute leakage?** No. Leakage would mean the *target*
(the Shopify category) or information only knowable *after* labeling leaks
into a feature. `source_category` is an ordinary input feature, exactly
like `product_type` or `brand` -- available before, not after, prediction.
It's most comparable to using a seller's own product-type dropdown as a
model feature, which is standard practice, not leakage.

**What happens when it's missing?** Every place `source_category` is used
(`CategoryIndex.query`, the vertical-mismatch and outdoor penalties) treats
`None` as "no signal" and skips the penalty entirely (see
`test_no_source_category_disables_penalties_without_crashing` in the test
suite) -- the system does not degrade to a crash or a biased default, it
degrades to the pre-fix TF-IDF-only behavior for that product.

**Train/test contamination:** Not applicable in the traditional sense --
this system does no training/fitting against labels (it's retrieval-based,
not a trained classifier), so there is no train/test split to contaminate.
Duplicate products (variants) DO appear identically classified across
color/size variants, which is expected and correct (a "Red Bar Stool" and
"Blue Bar Stool" should classify the same way) -- not a leakage concern.

## Approach A vs B: full catalogue, measured

Ran in two 2,500-row chunks per invocation due to this sandbox's single-CPU-
core compute ceiling (confirmed via `nproc` = 1); numbers below are the
genuine combined total across both chunks, not extrapolated.

```
Metric                          A: Original TF-IDF   B: Improved Lexical
---------------------------------------------------------------------
Products evaluated              4,999                 4,999
Accuracy                        NOT MEASURABLE (no ground truth)
NEEDS_REVIEW                    4,006 (80.1%)          3,875 (77.5%)
Auto-classified                   993 (19.9%)          1,124 (22.5%)
Mean confidence (classified)    65.4                    65.3
Mean confidence (all)           50.4                    49.3
Runtime (this sandbox, 1 core)  ~339s total             ~381s total
Products/sec                    ~14.6                   ~13.1
```

**Predictions that changed between A and B:** 1,415 / 4,999 (28.3%)
**Moved CLASSIFIED -> NEEDS_REVIEW** (B became more cautious): 41 products
**Moved NEEDS_REVIEW -> CLASSIFIED** (B found a confident, valid match A missed): 172 products

### The number that actually matters: wrong-domain confident misclassifications

This is the metric that isolates the specific bug this task set out to fix
-- how often does the system confidently (auto-classify) file a product
into an obviously wrong department (Toys, Household Cleaning, Appliances,
Kitchen Tools) for a furniture/lighting/bathroom product:

```
A (original TF-IDF):   31 / 993  classified rows in a wrong-domain category  (3.1%)
B (improved lexical):   2 / 1,124 classified rows in a wrong-domain category (0.18%)
```

That's a measured **94% reduction** in confidently-wrong, wrong-domain
classifications -- the real, quantified effect of the vertical-mismatch and
outdoor-modifier fixes, not an estimate.

**The 2 remaining wrong-domain cases in B**, both "Stainless Steel
Chandelier" products tagged `Lighting`, still land on `Household Cleaning
Supplies > Stainless Steel Cleaners`. Root cause: the vertical-mismatch
penalty only operates at the top-level Shopify vertical ("Home & Garden"),
and both "Lighting Fixtures" and "Household Cleaning Supplies" sit under
the SAME top-level "Home & Garden" vertical -- so the coarse per-vertical
signal can't distinguish them. This is a known, honestly-reported residual
limitation of the lexical fix; it needs either a finer (sub-vertical)
domain signal or genuine semantic understanding (Approach C) to resolve.

## Approach C: hybrid semantic

**Verified working, on the user's own internet-connected machine** (not
this sandbox) via the 12-case regression test:

```
"Lippa Round Marble Coffee Table"
  BEFORE (A): Toys & Games > Marble Track Sets                 (43.3, WRONG)
  AFTER  (C): Furniture > Tables > Accent Tables > Coffee Tables (61.4, CORRECT)

"Convene Outdoor Patio Sectional Sofa"
  BEFORE (A): Furniture > Outdoor Sectional Sofa Units (86.4)
  AFTER  (C): Furniture > Outdoor Sectional Sofa Units (99.3, higher confidence)
```

**Full-catalogue Approach C run: NOT completed.** This sandbox has no route
to huggingface.co (confirmed: every `HybridEmbedder.fit()` call in this
environment logs "Semantic embedding backend unavailable" and falls back to
lexical-only -- verified in the pytest suite via
`test_hybrid_embedder_semantic_flag_is_false_without_internet`). Run
`prototype/run_full_evaluation_semantic.py <path-to-catalogue>` on an
internet-connected machine to generate real Approach C numbers; the script
will write `evaluation/hybrid_results.csv` and
`evaluation/metrics_semantic.json` in exactly the same shape as the A/B
results above.

## Weight sweep (0.3-0.8 semantic/lexical)

**Not run.** Requires the semantic backend (Approach C), which requires the
internet-connected machine. `run_full_evaluation_semantic.py --sweep` will
run it on a 1,000-product sample and write `evaluation/weight_sweep.csv` --
see that script's docstring for why sweeping is done on a sample rather
than the full catalogue, and for the explicit caveat against treating the
result as a validated optimum without ground truth.

## Automated tests

```
$ pytest prototype/test_regression_suite.py -v
20 passed in 7.02s
```

Covers: normal successful classifications, known collision fixes (outdoor
sectional, bar stool, marble), missing/empty values, unknown source
categories, NEEDS_REVIEW decision logic (low confidence / ambiguous margin
/ clear winner / no matches), semantic-unavailable fallback behavior, and
embedding disk-cache round-trip / small-batch skip / corrupt-file handling.

## Code quality fixes made during this pass

| File | Change | Why |
|---|---|---|
| `taxonomy/classification/classifier.py` | Merged duplicate `build_product_text` definitions into one, with a `head_noun_boost` flag | The file had two definitions of the same function after an earlier edit; the second silently shadowed the first (dead code) |
| `taxonomy/classification/embedder.py` | Removed unused `get_default_embedder()` | Superseded by `get_hybrid_embedder()`, no longer called anywhere |
| `taxonomy/tasks.py` | Removed `models_f_increment()` wrapper, import `F` directly | Unnecessary indirection for a one-line Django `F()` expression |
| `prototype/test_hybrid_classifier.py` | `_run_old_baseline` now calls `build_product_text(..., head_noun_boost=False)` instead of hand-rebuilding the text string | The hand-copied version would silently drift out of sync with the real function on any future edit |
| `prototype/run_prototype.py` | Added `--no-fixes` and `--offset` flags | Needed for honest A/B comparison and for chunking the full-catalogue run around this sandbox's single-core compute ceiling |
| `taxonomy/classification/classifier.py` (session 2) | Added `_zscore_confidence()`, made it the default calibration | Fixes the TF-IDF-vs-SBERT calibration mismatch discovered from the full semantic run -- see the dedicated section above |
| `prototype/inspect_zscore_distribution.py` | **New** | Diagnostic tool to measure real z-score distributions per embedder, so calibration constants come from data, not guesses |

## Confidence calibration fix (session 2) — partially resolved, honestly disclosed

**The problem, measured:** the full-catalogue semantic run showed NEEDS_REVIEW
rising from 77.5% (lexical) to 87.6% (hybrid) despite the hybrid model
demonstrably fixing real classification errors (e.g. the marble/coffee-table
case). Root cause: `score_to_confidence()`'s power-curve was tuned by eye
against TF-IDF's raw cosine similarity range and never validated against
sentence-transformer cosine similarities, which are known to be far more
compressed (correct and incorrect matches both often land in 0.2-0.6).

**The fix implemented:** replaced the fixed absolute-similarity curve with
`_zscore_confidence()` -- a query-relative calibration. Instead of asking
"is this raw cosine value high in absolute terms", it asks "how many
standard deviations above this specific query's own candidate-score
distribution is the top pick", which self-normalizes to whatever numeric
range a given embedder happens to produce.

**What went wrong on the first attempt, and how it was caught:** the first
implementation used `Z_SCORE_CAP = 6.0`, chosen without checking real data.
Re-running the test suite immediately after the change (the same discipline
used throughout this project) showed every single TF-IDF confidence
collapsing to exactly 100.0 -- a clear regression, reported as a bug rather
than left in. Investigation showed real TF-IDF winners on this dataset have
z-scores of 15-50 (measured directly, not assumed), so a cap of 6 saturated
everything. `Z_SCORE_CAP` was corrected to 25.0 based on that measurement.

**Current state, honestly:** the corrected cap fixed the worst symptom
(uniform 100.0) and restored real differentiation on genuinely ambiguous
cases -- e.g. "Render Wall Mount Office Desk" now scores 84.5 (was flat
100.0), "Kingsley Stainless Steel Bathroom Chair" now scores 97.1 (was flat
100.0). But `inspect_zscore_distribution.py` shows that even within TF-IDF
alone, z-scores range from 15 to 50+ depending on query specificity
("Channel Tufted Armchair" peaks at z=50.9), so a single global cap still
isn't a complete fix -- it's measurably better than the pre-fix behavior,
not a finished, validated solution.

**What's still unverified:** whether `Z_SCORE_CAP=25.0` is appropriate for
the hybrid/semantic path. This sandbox cannot run sentence-transformers, so
the equivalent hybrid-mode z-score distribution has NOT been measured.
`prototype/inspect_zscore_distribution.py` exists specifically to produce
that measurement on an internet-connected machine. If hybrid z-scores are
systematically smaller than TF-IDF's (plausible, given SBERT's known
compression), the correct fix is an embedder-aware cap -- not implemented
yet, deliberately, because implementing it without real hybrid-mode numbers
would be exactly the kind of guess that caused the z=6.0 regression.

**Next step (requires your machine):**
```bash
cd prototype
python inspect_zscore_distribution.py
python run_full_evaluation_semantic.py "<path-to-Product_List.xlsx>"
```
Compare the new NEEDS_REVIEW rate against the pre-fix 87.6%, and report
back the hybrid z-score numbers so an embedder-aware cap can be implemented
from real data rather than another guess.

## Confidence calibration fix — resolved with embedder-aware caps (session 3, real data confirmed)

**Measured on the user's machine** via `inspect_zscore_distribution.py`,
confirming the prediction from session 2: hybrid z-scores are systematically
smaller than TF-IDF's, not just "probably" -- directly observed:

```
                              TF-IDF z (strong match)   Hybrid z (strong match)
Garner Bar Stool                    28.9                      11.3
Stellar Pendant Light                 -                       14.3
Quantum Bathroom Vanity                -                      11.0
```

**Effect of the single global cap=25.0 (interim fix, session 2):**
full-catalogue NEEDS_REVIEW improved from 87.6% to 79.9% -- real, measured
improvement, but hybrid mode was still being scored against a cap tuned for
TF-IDF's much larger range, systematically under-scoring genuinely strong
hybrid matches.

**Fix implemented (session 3):** `ZSCORE_CAP` is now a per-embedder value,
not a single global constant:
- `TfidfEmbedder.ZSCORE_CAP = 25.0` (measured TF-IDF range)
- `HybridEmbedder.ZSCORE_CAP` is a **property**, not a fixed value: it
  returns `14.0` (measured hybrid range) when the semantic backend is
  confirmed working, but falls back to `25.0` when `HybridEmbedder` has
  itself silently degraded to lexical-only (e.g. no internet) -- because in
  that fallback state its actual score distribution IS TF-IDF's, and using
  the compressed cap would then be wrong in the other direction. This
  fallback-state detection is covered by
  `test_hybrid_zscore_cap_matches_tfidf_when_semantic_unavailable` in the
  test suite (verified passing in this sandbox, where the fallback state is
  real, not simulated).

**Status: NOT yet re-verified with a full-catalogue run.** The 14.0 hybrid
cap is set from real measured data, but the full 4,999-product
NEEDS_REVIEW/confidence numbers under this corrected cap have not been
re-run. Next step: re-run `run_full_evaluation_semantic.py` once more to
confirm whether NEEDS_REVIEW improves further from 79.9%.

## Final full-catalogue semantic result (session 3, real, confirmed)

```
                        NEEDS_REVIEW    Auto-classified    Mean confidence (classified)
A: Original TF-IDF        80.1%            19.9%                65.4
B: Improved lexical       77.5%            22.5%                65.3
C: Hybrid (final cap)     73.9%            26.1%                94.0
```

The embedder-aware z-score cap (TF-IDF=25.0, Hybrid=14.0, both from real
measured data) brought hybrid mode from *worse* than lexical-only (87.6%
NEEDS_REVIEW under the miscalibrated version) to *better* than both other
approaches (73.9%).

**Open question, not resolved:** mean confidence for classified items
jumped to 94.0%, up from 66-70% in the intermediate (still-miscalibrated)
runs. Two explanations are consistent with this number and cannot be
distinguished without ground truth:
1. Genuine improvement -- the cap now correctly recognizes strong matches
   instead of suppressing them.
2. Renewed (milder) over-saturation -- cap=14.0 may still be slightly low,
   causing merely-good (not excellent) matches to also hit the ceiling.

**Recommended next step, not yet done:** manually spot-check a random
sample (e.g. 50-100) of the 1,305 auto-classified products against their
predicted category. If the vast majority genuinely look correct, 94% mean
confidence is real. If a meaningful fraction look wrong or borderline, the
cap should be raised (e.g. re-measure with `inspect_zscore_distribution.py`
on a wider, more diverse product sample than the 6 titles used so far, and
set the cap from the resulting distribution's actual "clearly correct" vs
"borderline" boundary, not just its maximum).
