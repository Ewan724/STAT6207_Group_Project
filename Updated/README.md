# AI CV Matching — Baseline Pipeline

Given a job description, rank anonymised candidate CVs and show a short, evidence-based reason for each
shortlisted profile. The pipeline runs entirely locally (no external APIs), uses a reproducible seed, and
keeps held-out labels out of every fitted component.

> **Scope:** 30 recruiter-labelled JD → hired-CV pairs, n is small and confidence intervals are wide.
> No statistical significance claims are made. M3 is the pre-registered primary model; other models are
> baselines/ablations.

## Quick start

```bash
# 1. install dependencies
python3 -m pip install -r "group assignment/requirements.txt"

# 2. make sure local Ollama is running with the extraction model
ollama serve            # in another terminal
ollama pull qwen3.5:4b

# 3. run everything (validate → extract → cluster → autoencoder → rank → report → checks)
python3 "group assignment/run_all.py"

# 4. open the 5-page report
streamlit run "group assignment/app.py"
```

Useful options:

```bash
python3 "group assignment/run_all.py" --from 02          # resume from keyword clustering
python3 "group assignment/run_all.py" --force-extraction # ignore LLM cache
python3 "group assignment/run_all.py" --skip-extraction  # reuse existing extraction outputs
```

## What changed after feedback

| Feedback | Fix in this repo |
|---|---|
| IDF must not be fitted on the hired CVs (or any held-out document) | `TfidfTransformer` is fitted on training rows only (`pool_cv` + non-duplicate `unlabelled_jd`). Metadata records `idf_fit: train_only_no_gt` in `models/vectorizer.json`, `models/autoencoder_config.json`, and `data/processed/ranking_config.json`. |
| Lexicographic tie-break ranks every `CAND-*` before every `CV-*` | Ranking ties are broken by `md5(cv_id)`, a deterministic hash. `scripts/07_quality_checks.py` audits every tied score group and writes `results/tables/tie_bias_audit.csv`. |
| Held-out role metadata could leak the JD label | Role family for each held-out hired CV is inferred from the CV title only, never copied from the paired JD. |

Other realised risks:

- SVD for M2 is fitted on training rows only, then applied to held-out rows.
- The autoencoder is trained on training rows only; held-out documents are transformed, never fitted.
- Keyword clusters are learned from the training corpus only.
- `P05` is no longer special-cased; all role families are parsed from the JD header.

## Repository layout

```
group assignment/
├── config.yaml                 # paths, Ollama settings, seed, hyper-parameters
├── run_all.py                  # ordered pipeline runner + logs
├── app.py                      # 5-page Streamlit report
├── requirements.txt
├── prompts/                    # extraction system + JD/CV templates
├── src/
│   ├── config.py               # config loading / project root
│   ├── data.py                 # PDF parsing, marker split, cleaning, PII masking
│   └── llm.py                  # Ollama client, JSON parsing, keyword validation
├── scripts/
│   ├── 00_validate_data.py     # corpus manifest, GT split, dedupe, alignment
│   ├── 01_extract_keywords.py  # local-LLM extraction with cache/resume
│   ├── 01b_extraction_quality.py
│   ├── 02_merge_keywords.py    # canonicalisation/clustering + cluster QA
│   ├── 03_build_autoencoder.py # weighted matrix, train-only IDF, AE-32
│   ├── 04_rank_and_evaluate.py # rankings, shortlists, metrics, CIs
│   ├── 05_error_analysis.py    # failure taxonomy, case studies, recommendations
│   ├── 06_report_figures.py    # report figures + comparison tables
│   ├── 07_quality_checks.py    # leakage/tie-bias/integrity checks
│   └── 08_make_validation.py   # generates VALIDATION.md from run artifacts
├── data/processed/             # JSONL manifests, GT, matrices, rankings, metrics
├── data/cache/llm/             # per-document extraction cache (keyed by prompt hash)
├── models/                     # vectorizer metadata, AE config, autoencoder.pkl
├── results/figures/            # all report figures
├── results/tables/             # comparison tables, audits
├── results/error_analysis.md
├── logs/
├── README.md
├── MATCHING_GUIDE.md           # extraction schema, weights, and human-in-the-loop use
└── VALIDATION.md               # generated run record + feedback audit
```

## Data protocol

Inputs are read-only:

- `CV/` — 100 anonymised pool CVs.
- `JD + Hired CV/` — 30 anonymised PDFs, each containing a JD followed by the hired candidate's CV,
  separated by the literal marker `CV OF THE HIRED CANDIDATE`. The original 10 pairs (P01–P10) were
  extended with 20 new pairs (P11–P30); the pipeline discovers them by the `P*.pdf` naming pattern and
  derives all IDs from the filenames.
- `Manatal Examples – JD & CV (anonymised).xlsx` — 50 unlabelled JDs and 100 CV metadata rows.

The 30 GT PDFs are split at the marker into 30 held-out JDs and 30 held-out hired CVs. Hired CVs are
**separate candidates**, not added to the pool. Unlabelled JDs whose cosine similarity to a GT JD is
≥ 0.90 are excluded from training (5 in this run). Candidate IDs are neutral (`CAND-101` … `CAND-130`)
and do not encode the pairing order beyond the file's own `Pxx` label.

Text is cleaned (headers/page markers removed), PII is masked before any LLM call, and each PDF's SHA-256
is recorded in the manifest.

## Method

1. **Extraction** — local Ollama `qwen3.5:4b` (`temperature=0`, `seed=42`, `think=false`) returns schema-
   constrained JSON. Every keyword must occur in the source text (alias-aware check), otherwise it is
   dropped. Failed JSON is retried, then falls back deterministically.
2. **Canonicalisation** — character TF-IDF → SVD → agglomerative clustering, plus a curated alias table
   and confusable-split rules (`Java` vs `JavaScript`, `SQL` vs `NoSQL`, `WMS` vs `OMS`, …).
3. **Representation** — each document is a weighted count vector over canonical clusters:
   must-have 3.0, tools/technologies 2.0, CV skills 2.0, domains 1.5, nice-to-have 1.0,
   responsibilities/soft skills/certifications 0.5.
4. **IDF** — fitted on training documents only, then L2-normalised.
5. **Autoencoder** — 256 → 64 → 32 → 64 → 256, ReLU, reconstruction objective
   (`sklearn.neural_network.MLPRegressor`; see deviations in `VALIDATION.md`). The 32-d bottleneck is
   L2-normalised and used for cosine ranking.
6. **Ranking** — cosine similarity between the JD embedding and every candidate embedding. Ties are
   broken by `md5(cv_id)`.
7. **Shortlist reasons** — must-have coverage, missing must-haves, role family, score.

## Models compared

| ID | Model | Role |
|---|---|---|
| M0 | Random | Sanity baseline |
| M1 | TF-IDF cosine (train-only IDF) | Sparse lexical baseline |
| M2 | SVD-32 cosine (fit on train only) | Dense unsupervised baseline |
| **M3** | **AE-32 cosine** | **Primary, chosen a priori** |
| M4 | AE + role-metadata bonus | Exploratory ablation |
| M5 | AE + must-have coverage | Exploratory ablation |
| M6 | Role-family heuristic | Exploratory upper-bound heuristic |

The primary model was chosen by reconstruction/validation protocol before looking at held-out recall.
M4–M6 are reported for context and are **not** used to select the headline result.

## Evaluation

- One relevant CV per JD; Recall@10 is the headline metric.
- Also reported: Hit@1, Hit@5, MRR@10, nDCG@10, Precision@10.
- 95% intervals: Wilson and 10,000-sample bootstrap (seed 42).
- Empirical random baseline and the analytic expectation `10/N` are reported.
- Per-role breakdown, failure taxonomy, and case studies are in `results/error_analysis.md`.
- Extraction quality is audited two ways without inventing labels: **grounding** (share of extracted
  keywords whose tokens appear in the source document) and **coverage** (share of recruiter Excel skill
  strings represented by extraction). A 20-document random sample is written to
  `results/tables/extraction_manual_audit_sample.csv` for human spot-checking.

## Results

<!-- RESULTS:START -->
**Primary model (M3 AE-32):** 13/30 hits, Recall@10 = 0.433, 95% bootstrap CI [0.267, 0.600]. Random expectation ≈ 0.077.

| model | n | hits | Recall@10 | Hit@1 | Hit@5 | MRR@10 | nDCG@10 | CI low | CI high |
|---|---|---|---|---|---|---|---|---|---|
| M0 random | 30 | 1 | 0.033 | 0.000 | 0.000 | 0.004 | 0.010 | 0.000 | 0.100 |
| M1 TF-IDF | 30 | 19 | 0.633 | 0.200 | 0.500 | 0.334 | 0.405 | 0.467 | 0.800 |
| M2 SVD-32 | 30 | 20 | 0.667 | 0.067 | 0.333 | 0.219 | 0.323 | 0.500 | 0.833 |
| M3 AE-32 (primary) | 30 | 13 | 0.433 | 0.167 | 0.300 | 0.229 | 0.276 | 0.267 | 0.600 |
| M4 AE + metadata | 30 | 26 | 0.867 | 0.267 | 0.467 | 0.375 | 0.486 | 0.733 | 0.967 |
| M5 AE + must-have | 30 | 12 | 0.400 | 0.133 | 0.200 | 0.187 | 0.235 | 0.233 | 0.567 |
| M6 role heuristic | 30 | 29 | 0.967 | 0.333 | 0.567 | 0.455 | 0.571 | 0.900 | 1.000 |

**Negative result (reported, not tuned away):** the pre-registered AE-32 primary is weaker than the lexical M1/M2 baselines; M4 and M6 show that role metadata is highly predictive, but they remain exploratory. The primary model was not switched after seeing held-out recall.

See `VALIDATION.md` for the tech-only subset, feedback audit, and deviations.
<!-- RESULTS:END -->

Full run record, confidence intervals, feedback audit, and deviations are in `VALIDATION.md`. All
numbers above are generated by `scripts/08_make_validation.py` so the README cannot drift from the run.

## Reproducibility

- Seed 42 for Python, NumPy, sklearn, SVD, bootstraps, random baseline, and t-SNE.
- LLM calls use `temperature=0`, `seed=42`; every response is cached by a SHA-256 of model + prompts.
- `run_all.py` records per-stage wall time in `logs/run_all.log` and `logs/run_all_summary.json`.
- `scripts/07_quality_checks.py` fails loudly if held-out documents enter the training corpus, if IDF
  metadata is wrong, or if the candidate pool size changes unexpectedly.

## Limitations

- n=30 labelled pairs; wide confidence intervals; differences between nearby models are not established.
- The 30 available pairs include non-tech roles, while the brief is tech-first; a tech-only subset is
  reported separately in `VALIDATION.md` and the report app.
- The label is "hired", which is not necessarily "best on paper" (recruiter context, budget, availability).
- No salary/notice/location/language hard filters in this baseline.
- LLM extraction noise and PDF truncation can drop evidence.
- P08 (Field Service Engineer) has no exact keyword-cluster match after train-only canonicalisation; its
  M1/M2 query vector is all-zero, so P08 is ranked by the hash tie-break, not content. P08 is
  uninformative for all models and is reported as a representation limitation in `VALIDATION.md`.
- The old lexicographic tie-break would have inflated M1/M2 Recall@10 by one hit each through an
  all-zero-score tie; the hash tie-break removes that ID-order artefact.
- Keyword clustering is heuristic; over/under-merging is possible.
- The AE optimises reconstruction, not ranking.
- M6's role-family heuristic uses a coarse title signal and is optimistic; it is not a deployable model.
- The autoencoder is implemented with sklearn (PyTorch `clip_grad_norm_` segfaulted in this environment).
