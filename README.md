# afcd-label-audit

> **Automated Label Auditing & Selective Food-Group Suggestion for the Australian Food Composition Database (AFCD)**

[![Tests](https://img.shields.io/badge/tests-87%20passed-success)](tests/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A single stratified train/test split with a Random Forest reaches **92.8% accuracy** on this dataset. This repository asks what that number is actually worth: *is it an artifact of sibling leakage between near-identical foods, what is a nutrient classifier genuinely useful for in database curation, and which conclusions survive leakage-aware evaluation?*

---

## 1. System Architecture & Workflows

```mermaid
flowchart TD
    subgraph Data["1. Input Data (AFCD Release 3)"]
        Raw["1,567 Foods × 245 Nutrients<br/>(19 Groups, 57% Missingness)"]
    end

    subgraph Pipeline["2. Leakage-Safe Pipeline (Fitted inside Folds Only)"]
        Filter["ObservedVarianceFilter"] --> Impute["Imputer (Zero / Mask)"]
        Impute --> Scale["log1p + StandardScaler"]
        Scale --> Model["Regularised Logistic Regression (C=0.1)"]
    end

    subgraph Eval["3. Dual Evaluation Protocol"]
        direction TB
        Rand["Protocol A: Random 5-Fold<br/><i>Close relatives in training</i><br/><b>Macro-F1: 0.873 [0.838, 0.887]</b>"]
        Sub["Protocol B: Subcategory Group 5-Fold<br/><i>Unseen novel food types (OOD)</i><br/><b>Macro-F1: 0.613 [0.537, 0.651]</b>"]
    end

    subgraph Operations["4. Dual Operational Workflows"]
        direction TB
        subgraph WF1["Workflow 1: Database Audit (Batch)"]
            AuditEngine["Score: 1 - P(assigned)"] --> NoiseExp["Validated on Synthetic Noise<br/><b>AUROC 0.98–0.99</b>"]
            NoiseExp --> Queue["<b>review_queue.csv</b><br/>8% flagged (21.9% Borrowed vs 4.8% Recipe)"]
        end
        subgraph WF2["Workflow 2: New Food Ingestion (Selective Prediction)"]
            NewFood["New Nutrient Vector"] --> Threshold{"Confidence ≥ τ ?"}
            Threshold -- "High Conf (90.9% foods)" --> AutoLabel["Auto-Suggest Top 3<br/>(Accuracy ≥ 95%)"]
            Threshold -- "Low Conf / Novel OOD" --> HumanReview["Flag: needs_review = True"]
        end
    end

    Raw --> Pipeline
    Pipeline --> Eval
    Eval --> Operations
```

---

## 2. Problem Framing & Intended Scope

AFCD assigns every food a 5-digit classification code by hand. Maintaining consistency across thousands of entries over decades creates human error, boundary disputes, and provenance discrepancies.

| Dimension | Specification |
|---|---|
| **Core Task** | 1. **Audit:** Rank existing entries by contradiction between assigned group and chemical nutrients.<br/>2. **Suggest:** Propose top-3 candidate groups for newly ingested foods with abstention. |
| **Intended Users** | Database curators and data stewards at food composition agencies (human-in-the-loop). |
| **Decision Supported** | Triage queue prioritizing which database entries need human inspection first. |
| **Non-Goals / Out of Scope** | Autonomous relabelling without human review; foods outside AFCD; dietary/medical claims. |

---

## 3. Quick Start

The repository provides a compact, unified CLI with four specialized commands:

```bash
# 1. Setup environment
git clone <this-repo> && cd afcd-label-audit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Download the AFCD workbook yourself (it is not redistributed; see DATA.md)
#    and place it at data/raw/"AFCD Release 3 - Nutrient profiles.xlsx"
#    Then validate its checksum and schema
afcd-audit check-data

# 3. Reproduce complete benchmark & audit validation (writes reports/)
afcd-audit run

# 4. Train production artifact with calibrated 95% precision threshold
afcd-audit train --target-accuracy 0.95

# 5. Score unlabelled foods with selective prediction
#    my_foods.csv: one row per food, columns named like the workbook's nutrient columns
#    (missing nutrients may be left blank), plus an optional "Food Name" column
afcd-audit predict --input my_foods.csv --output suggestions.csv

# 6. Run unit tests (87 passing tests on synthetic fixtures; no dataset required)
pytest
```

---

## 4. Key Findings

All figures are out-of-fold from 3× repeated 5-fold CV with 95% cluster-bootstrap intervals (see [`reports/RESULTS.md`](reports/RESULTS.md) for full logs):

1. **Evaluation Protocol Changes the Answer More Than Model Architecture:**
   * Under standard random splits (where near-relatives like "raw beef" and "grilled beef" sit in both train and test), top models achieve **0.850–0.878 macro-F1**.
   * Under group-stratified subcategory splits (holding out entire food categories), macro-F1 drops to **0.493–0.613** (an absolute drop of **0.259–0.378**).
   * A single random split answers only whether the model recognizes familiar food variants, not novel foods.

2. **Linear Models Generalise Better Than Tree Ensembles on Sparse Tabular Features:**
   * Regularized Logistic Regression ($C=0.1$ on log-scaled nutrients) matches Random Forest on random splits (**0.873 vs 0.850** macro-F1) but significantly outperforms it on unseen subcategories (**0.613 vs 0.510**; paired bootstrap difference $+0.102$, 95% CI $[0.019, 0.153]$).
   * A plausible (untested) explanation is that smooth linear boundaries extrapolate better to unfamiliar, sparse feature spaces than axis-aligned splits; no experiment here isolates the cause.

3. **Missingness Alone Is a Strong Predictor:**
   * A diagnostic Random Forest trained **exclusively on the binary null-mask** (zero nutrient values shown) achieves **70.3% accuracy** (vs 22.6% majority baseline), but only 0.586 macro-F1 on random splits and 0.250 on unseen sub-categories.
   * In nutritional databases, which nutrients are measured vs left unrecorded is itself a strong proxy for food identity.

4. **Audit Ranking Successfully Recovers Label Noise:**
   * Injecting 2–10% synthetic uniform label noise proves that sorting by $1 - P(\text{assigned})$ recovers corrupted entries with **0.98–0.99 AUROC** (Precision@k: 0.69–0.83 vs 0.02–0.10 chance).
   * In clean AFCD data, entries with `Derivation = Borrowed` are flagged **4.5× more frequently** than `Recipe` entries (21.9% vs 4.8%), demonstrating audit utility for data provenance review.

5. **Selective Prediction Collapses on Out-of-Distribution Data:**
   * Setting a confidence threshold for 95% accuracy covers **90.9%** of foods under familiar distributions, but coverage collapses to **0.3%** on unseen sub-categories. Auto-suggestion is safe only when near-relatives exist.

![Benchmark Macro-F1](reports/figures/benchmark_macro_f1.png)

---

## 5. Dual Evaluation Protocol: Random vs. Subcategory

| Protocol | Splitting Strategy | Operational Meaning |
|---|---|---|
| `random` | Stratified 5-Fold | Ingesting a new food whose close botanical/culinary relatives exist in the database. |
| `subcategory` | Stratified Group 5-Fold on 3-digit prefix | Ingesting an entirely novel food category with no near-relatives. |

### Benchmark Summary (Out-of-Fold)

| Model Configuration | Random Macro-F1 [95% CI] | Subcategory Macro-F1 [95% CI] | Generalisation Drop | Top-3 Acc (Random) |
|---|---|---|---|---|
| Majority Baseline | 0.019 [0.018, 0.021] | 0.010 [0.003, 0.024] | -0.009 | 0.488 |
| Decision Tree | 0.722 [0.696, 0.759] | 0.389 [0.314, 0.446] | -0.333 | 0.827 |
| Random Forest (zero-fill) | 0.850 [0.823, 0.877] | 0.510 [0.430, 0.572] | -0.340 | 0.976 |
| HistGradientBoosting | 0.878 [0.849, 0.900] | 0.499 [0.410, 0.567] | -0.379 | 0.981 |
| **Logistic Regression (C=0.1)** | **0.873 [0.838, 0.887]** | **0.613 [0.537, 0.651]** | **-0.260** | **0.979** |
| *Diagnostic (Missing Mask Only)* | *0.586 [0.538, 0.602]* | *0.250 [0.196, 0.283]* | *-0.336* | *0.849* |

---

## 6. Repository Layout

```text
src/afcd_audit/
├── cli.py         # Entrypoint: check-data, run, train, predict
├── data.py        # Loading, deduplication, schema validation, SHA-256 checks
├── preprocess.py  # Leakage-safe transformers (fitted strictly inside training folds)
├── models.py      # Pipelines for linear, tree, and diagnostic missingness estimators
├── evaluate.py    # Stratified group splitters, out-of-fold inference, cluster bootstrap
├── audit.py       # Review queue generation and synthetic noise injection
├── metrics.py     # Macro-F1, selective prediction risk-coverage, calibration (ECE)
├── model_io.py    # Joblib serialization with provenance metadata and prediction logic
└── plots.py       # Visualization routines for benchmark and calibration charts

tests/             # 87 automated tests: pipeline integrity, metric maths, boundary and metamorphic checks
reports/           # Generated benchmark metrics, figures, and review_queue.csv
DATA.md            # Raw data source documentation, license terms, and provenance
MODEL_CARD.md      # Intended use, limitations, calibration, and ethical considerations
```

---

## 7. Known Threats to Validity

1. **Shared CV Folds for Selection & Reporting:** Reported primary model scores are mildly optimistic because hyperparameter $C=0.1$ was selected on the same folds.
2. **Synthetic Uniform Noise vs Systematic Real Errors:** Synthetic audit validation flips labels uniformly; real human curation errors often concentrate between nutritionally adjacent groups.
3. **Absence of Domain Verification:** The 125 flagged entries in `review_queue.csv` reflect statistical contradictions with nutrient chemistry, not verified expert nutritionist judgements.
4. **Zero-Imputation Assumption:** While domain-appropriate for macronutrients, treating unmeasured trace minerals as zero remains an approximation.

---

## 8. License & Attribution

- **Code:** [MIT License](LICENSE).
- **Data:** Australian Food Composition Database (AFCD) Release 3, Food Standards Australia New Zealand (FSANZ). Data is not redistributed; download instructions and checksums are provided in [DATA.md](DATA.md).
