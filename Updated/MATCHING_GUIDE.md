# Matching Guide — what to extract and how much it matters

This guide defines the extraction schema and the weighting used by the baseline. It is written so a
recruiter can audit a shortlist, and so the pipeline's choices can be challenged and revised.

## 1. From a job description

| Field | Why it matters | Example |
|---|---|---|
| `job_title`, `role_family` | Coarse role fit; also used by the heuristic baseline | `Data Engineer`, `Data & AI` |
| `seniority` | Avoids over/under-levelling | `mid`, `senior`, `lead` |
| `location`, `remote` | Hard filter in production; not applied in this baseline | `Kuala Lumpur, Malaysia`, `hybrid` |
| `min_years_experience` | Relevant-experience gate | `3` |
| `must_have_keywords` | Highest-weight evidence; a shortlist should cover most of these | `Apache Spark`, `SQL`, `data modelling` |
| `nice_to_have_keywords` | Differentiates otherwise similar candidates | `dbt`, `Airflow` |
| `tools_technologies` | Concrete, verifiable tools | `Python`, `PostgreSQL`, `AWS` |
| `domain_knowledge` | Industry/domain context | `semiconductor`, `fund accounting` |
| `education_requirements`, `certifications` | Only material when the role explicitly requires them | `CFA`, `AWS Solutions Architect` |
| `languages` | Hard filter in production | `Bahasa Indonesia`, `English` |
| `soft_skills`, `key_responsibilities` | Low-weight context; not a substitute for hard evidence | `stakeholder management` |

**Rule:** a keyword must appear in the JD or be a standard alias of an appearing phrase. The extractor
rejects anything it cannot ground in the source text.

## 2. From a CV

| Field | Why it matters | Notes |
|---|---|---|
| `current_title`, `current_company` | Role/seniority proxy; display only in this baseline | Extracted from the CV, never the paired JD |
| `role_family` | Coarse fit for the heuristic baseline | Inferred from the CV title only for held-out CVs |
| `seniority`, `total_years_experience` | Relevant-experience proxy | Years are `null` when dates are truncated/overlapping |
| `skills` | Actual capabilities | Must be evidenced in the CV text |
| `tools_technologies` | Concrete tooling | Canonicalised (`GCP` → `Google Cloud Platform`) |
| `domains` | Industry/domain background | e.g. `fintech`, `warehouse automation` |
| `education`, `certifications` | Only when relevant to the role | Not a global proxy for quality |
| `languages`, `locations` | Hard filters in production | Not applied in this baseline |
| `soft_skills` | Low-weight context | Excluded from must-have coverage |
| `work_history` | Tenure/stability context | Not used in the baseline score |

**Rule:** extract skills actually used, not skills implied by a job title. "Marketing Manager" does not
imply `SEO`, `HubSpot`, or `SQL`.

## 3. Canonicalisation policy

Raw terms are normalised before counting:

- Lower-case, trim punctuation, collapse whitespace.
- Apply a curated alias table: `js`/`javascript` → `JavaScript`; `gcp` → `Google Cloud Platform`;
  `postgres` → `PostgreSQL`; `powerbi` → `Power BI`; `fp&a` → `FP&A`; and so on.
- Cluster remaining variants with character TF-IDF → SVD → agglomerative clustering.
- Split confusable terms that must never merge: `Java` vs `JavaScript`, `C` vs `C++`/`C#`,
  `React` vs `React Native`, `SQL` vs `NoSQL`, `MySQL` vs `SQL Server`, `AWS` vs `GCP`,
  `WMS` vs `OMS`, `UI` vs `UX`.
- Clusters are learned from training documents only; held-out JD/CV keywords are mapped onto the
  learned cluster vocabulary.

## 4. Weights used in the baseline

Each document becomes a weighted count vector over canonical clusters:

| Evidence | Weight | Rationale |
|---|---|---|
| JD must-have keyword | 3.0 | Highest-signal requirement |
| JD tools / technologies | 2.0 | Concrete and verifiable |
| CV skills | 2.0 | Core capability evidence |
| CV tools / technologies | 2.0 | Concrete tooling |
| JD domain knowledge | 1.5 | Industry context |
| CV domains | 1.5 | Domain fit |
| JD nice-to-have keyword | 1.0 | Tie-breaker between similar candidates |
| JD responsibilities / soft skills | 0.5 | Context only; low precision |
| CV soft skills / certifications | 0.5 | Context only |
| CV education (degree / field) | 0.5 | Low-weight; only material when the role requires it |

The vector is L2-normalised after IDF weighting. This makes a long CV with many listed skills no
automatically better than a focused CV that matches the must-haves.

## 5. Scoring and ranking

1. Fit IDF on training documents only.
2. Train the autoencoder (256 → 64 → 32 → 64 → 256) on training documents only.
3. Embed every JD and CV in the 32-d bottleneck, L2-normalise.
4. Score = cosine similarity between the JD embedding and each CV embedding.
5. Rank descending. Break exact ties with `md5(cv_id)` — never with lexicographic ID order.

The shortlist reason reports must-have coverage, missing must-haves, role family, and the score. It is a
summary of evidence, **not** an explanation of the neural network's internal weights.

## 6. What the baseline deliberately does not do

- No salary, notice-period, location, time-zone, or language hard filters (the brief lists these as
  production filters; the baseline evaluates content matching only).
- No learning-to-rank or supervised fine-tuning on the 30 labels; that would overfit at this sample size.
- No use of the "hired" label as an input feature.
- No external APIs, scraping, or un-masked personal data.

## 7. Human-in-the-loop use

Treat the output as a **shortlist assistant**:

- Review the must-have coverage and missing must-haves before rejecting a candidate.
- Check hard constraints (location, salary, notice, language) outside the model.
- Record disagreements as new labelled pairs; they are more valuable than tweaking weights on 30 cases.
- Re-run `scripts/07_quality_checks.py` after any data or scoring change to confirm no held-out leakage
  and no ID-based tie bias.
