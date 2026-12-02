# Error Analysis

Primary model: **M3 AE-32 cosine** (pre-registered by validation reconstruction loss; not tuned on test recall). Comparison: **M1 TF-IDF**.

Feedback fixes applied: IDF fit on training corpus only (no GT JDs/hired CVs); tie-break uses deterministic hash of CV ID, not lexicographic ID.

## P01 — Regional Finance Controller
- Ground truth: `CAND-101` (Regional Finance Manager, Cardia Bioplastics (Malaysia) Sdn Bhd). AE-32: **MISS** (rank 24), score 0.881.
- Top-1: `CV-088` Senior Human Resources Officer (score 0.957, margin -0.077). Must-have cov hired/top1: 1.00/0.00.
- Primary failure: `E8_label_noise_or_recruiter_context`. Missing must-haves (hired): n/a. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P02 — Sales Manager in Indonesia
- Ground truth: `CAND-102` (Technical Sales Specialist, PT. Chemico Surabaya). AE-32: **HIT** (rank 7), score 0.931.
- Top-1: `CV-057` Account Manager (score 0.957, margin -0.026). Must-have cov hired/top1: 0.00/1.00.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P03 — GTM Marketing Manager / Lead
- Ground truth: `CAND-103` (Head of Growth & Digital Transformation, Step Ahead). AE-32: **HIT** (rank 2), score 0.961.
- Top-1: `CV-097` Founding Head of Indonesia (score 0.973, margin -0.011). Must-have cov hired/top1: 0.00/0.67.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P04 — Data Engineer
- Ground truth: `CAND-104` (Data Engineer, BP). AE-32: **HIT** (rank 8), score 0.946.
- Top-1: `CV-043` Senior Data Scientist (score 0.989, margin -0.043). Must-have cov hired/top1: 0.83/0.50.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P05 — Product Manager — WMS & Warehouse Integrations
- Ground truth: `CAND-105` (Senior Product Manager, Shopee International). AE-32: **MISS** (rank 38), score 0.903.
- Top-1: `CV-061` Key Account Manager (score 0.959, margin -0.056). Must-have cov hired/top1: 0.00/0.75.
- Primary failure: `E4_hard_negative_lookalike`. Missing must-haves (hired): Business Development; Operations; Supply Chain; Inventory Management. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P06 — Deployment Strategist
- Ground truth: `CAND-106` (Principal, Data Science, Boston Consulting Group). AE-32: **MISS** (rank 30), score 0.928.
- Top-1: `CAND-114` Sales Engineer - Robotics (score 0.975, margin -0.047). Must-have cov hired/top1: 0.00/0.25.
- Primary failure: `E4_hard_negative_lookalike`. Missing must-haves (hired): Communication; Project Management; Stakeholder Management; API. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P07 — Marketing Manager (HK & SG)
- Ground truth: `CAND-107` (Marketing Manager, HKT Enterprise Solutions). AE-32: **MISS** (rank 44), score 0.869.
- Top-1: `CV-054` UX/UI Design Intern (score 0.971, margin -0.102). Must-have cov hired/top1: 0.25/0.50.
- Primary failure: `E4_hard_negative_lookalike`. Missing must-haves (hired): Communication; ATS; Canva. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P08 — Field Service Engineer (FSE)
- Ground truth: `CAND-108` (Field Service Engineer, Tokyo Electron Singapore Pte Ltd). AE-32: **MISS** (rank 30), score 0.940.
- Top-1: `CV-019` Tech Lead (score 0.968, margin -0.029). Must-have cov hired/top1: 0.00/0.00.
- Primary failure: `E2_no_must_have_signal`. Missing must-haves (hired): n/a. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P09 — Tech Lead
- Ground truth: `CAND-109` (Tech Lead, JaGaApp / Red Ideas Holdings Berhad). AE-32: **MISS** (rank 24), score 0.919.
- Top-1: `CAND-103` Head of Growth & Digital Transformation (score 0.965, margin -0.045). Must-have cov hired/top1: 0.40/0.00.
- Primary failure: `E8_label_noise_or_recruiter_context`. Missing must-haves (hired): Project Management; Architected; Inventory Management. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P10 — Regional Lead Designer UI/UX
- Ground truth: `CAND-110` (Lead, UI/UX, My E.G. Services Bhd). AE-32: **MISS** (rank 11), score 0.914.
- Top-1: `CAND-116` Senior UI/UX Designer (score 0.958, margin -0.043). Must-have cov hired/top1: 0.50/0.50.
- Primary failure: `E8_label_noise_or_recruiter_context`. Missing must-haves (hired): Agile environments. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P11 — Human Resources Manager
- Ground truth: `CAND-111` (HR Operation Manager, DataPost Pte Ltd). AE-32: **HIT** (rank 5), score 0.944.
- Top-1: `CV-085` Director of Purchasing (score 0.956, margin -0.012). Must-have cov hired/top1: 0.14/0.00.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P12 — Full Stack Developer
- Ground truth: `CAND-112` (Senior Software Engineer, Nanovest). AE-32: **MISS** (rank 17), score 0.943.
- Top-1: `CAND-120` AI Data Scientist (score 0.965, margin -0.021). Must-have cov hired/top1: 0.00/0.00.
- Primary failure: `E1_must_have_coverage_low`. Missing must-haves (hired): English. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P13 — Partner Marketing Specialist
- Ground truth: `CAND-113` (Manager, Integrated Marketing, Alibaba International Digital Commerce Group (Taobao Tmall Global – Malaysia)). AE-32: **HIT** (rank 10), score 0.936.
- Top-1: `CV-099` Vice President, Consulting (score 0.968, margin -0.032). Must-have cov hired/top1: 0.50/1.00.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P14 — Sales Manager Thailand
- Ground truth: `CAND-114` (Sales Engineer - Robotics, ABB). AE-32: **HIT** (rank 1), score 0.970.
- Top-1: `CAND-114` Sales Engineer - Robotics (score 0.970, margin 0.000). Must-have cov hired/top1: 0.00/0.00.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P15 — Business Analyst
- Ground truth: `CAND-115` (Business Analyst, Agent Innovation). AE-32: **MISS** (rank 13), score 0.933.
- Top-1: `CV-088` Senior Human Resources Officer (score 0.968, margin -0.034). Must-have cov hired/top1: 0.00/0.20.
- Primary failure: `E1_must_have_coverage_low`. Missing must-haves (hired): Data Analysis; Stakeholder Management; Microsoft Azure; Docker; ATS. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P16 — UI/UX Designer
- Ground truth: `CAND-116` (Senior UI/UX Designer, FPT Software, Malaysia). AE-32: **HIT** (rank 2), score 0.964.
- Top-1: `CAND-103` Head of Growth & Digital Transformation (score 0.964, margin -0.001). Must-have cov hired/top1: 0.33/0.00.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P17 — AI FS Engineer (LLM & Optimization Focus)
- Ground truth: `CAND-117` (Data Scientist, SingularityNET). AE-32: **MISS** (rank 31), score 0.925.
- Top-1: `CAND-105` Senior Product Manager (score 0.980, margin -0.054). Must-have cov hired/top1: 0.33/0.67.
- Primary failure: `E4_hard_negative_lookalike`. Missing must-haves (hired): Performance Optimization; Google Analytics. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P18 — Product Manager
- Ground truth: `CAND-118` (Senior Product Manager, Marketplace Order Conversion, Shopee, Sea Group). AE-32: **MISS** (rank 38), score 0.883.
- Top-1: `CAND-124` Business Development Representative (score 0.954, margin -0.071). Must-have cov hired/top1: 0.00/0.00.
- Primary failure: `E1_must_have_coverage_low`. Missing must-haves (hired): Content Strategy; Brand Consistency; Inventory Management; Agile environments. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P19 — Regional Lead, UI/UX
- Ground truth: `CAND-119` (Digital Product Design Manager, GeneJunction Sdn. Bhd). AE-32: **HIT** (rank 9), score 0.941.
- Top-1: `CAND-103` Head of Growth & Digital Transformation (score 0.974, margin -0.033). Must-have cov hired/top1: 0.33/0.00.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P20 — Data Scientist
- Ground truth: `CAND-120` (AI Data Scientist, Samsung R&D Institute Indonesia). AE-32: **MISS** (rank 11), score 0.948.
- Top-1: `CV-044` Senior Machine Learning Engineer (score 0.972, margin -0.023). Must-have cov hired/top1: 0.00/0.00.
- Primary failure: `E1_must_have_coverage_low`. Missing must-haves (hired): CI/CD; Lazada. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P21 — DevOps Engineer
- Ground truth: `CAND-121` (Site Reliability Engineer, ExxonMobil). AE-32: **HIT** (rank 5), score 0.970.
- Top-1: `CAND-104` Data Engineer (score 0.985, margin -0.015). Must-have cov hired/top1: 0.73/0.55.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P22 — Business Development - US & EMEA
- Ground truth: `CAND-122` (Senior Sales Development Representative, Undisclosed company (UKI & MENA region)). AE-32: **MISS** (rank 20), score 0.890.
- Top-1: `CV-019` Tech Lead (score 0.946, margin -0.056). Must-have cov hired/top1: 0.33/0.00.
- Primary failure: `E8_label_noise_or_recruiter_context`. Missing must-haves (hired): Business Development; Deployed; Accounting; presentation skills. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P23 — Sr. Video Editor (Traditional & AI tools)
- Ground truth: `CAND-123` (AI Video Editor, Freelance). AE-32: **MISS** (rank 13), score 0.912.
- Top-1: `CV-051` Video Editor & Animator (score 0.967, margin -0.055). Must-have cov hired/top1: 0.33/0.67.
- Primary failure: `E4_hard_negative_lookalike`. Missing must-haves (hired): Project Management; Kling. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P24 — SDR - PH (US Market)
- Ground truth: `CAND-124` (Business Development Representative, Pokit Innovations (Part time)). AE-32: **HIT** (rank 1), score 0.959.
- Top-1: `CAND-124` Business Development Representative (score 0.959, margin 0.000). Must-have cov hired/top1: 1.00/1.00.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P25 — HR (Part-time)
- Ground truth: `CAND-125` (Lead HR Business Partner Advisor, Group People, Dyson Operations Pte Ltd). AE-32: **MISS** (rank 64), score 0.871.
- Top-1: `CV-088` Senior Human Resources Officer (score 0.957, margin -0.085). Must-have cov hired/top1: 0.00/0.50.
- Primary failure: `E4_hard_negative_lookalike`. Missing must-haves (hired): MS Office; Operations. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P26 — Data Project Manager
- Ground truth: `CAND-126` (Manager, Business Analytics (Retail), The Hong Kong Jockey Club). AE-32: **MISS** (rank 11), score 0.938.
- Top-1: `CAND-115` Business Analyst (score 0.964, margin -0.026). Must-have cov hired/top1: 0.00/0.25.
- Primary failure: `E4_hard_negative_lookalike`. Missing must-haves (hired): JIRA; Project Management; Collaboration; Inventory Management. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P27 — Business Intelligence Analyst (ID)
- Ground truth: `CAND-127` (Business Intelligence, Nanovest). AE-32: **MISS** (rank 26), score 0.934.
- Top-1: `CAND-115` Business Analyst (score 0.975, margin -0.041). Must-have cov hired/top1: 0.00/0.00.
- Primary failure: `E1_must_have_coverage_low`. Missing must-haves (hired): Node.js; Communication; FAISS; Kling; Hospitality. Likely improvement: better must-have weighting/filtering, extraction, domain/metadata signals.

## P28 — Staff Engineer (Rust, based in SG)
- Ground truth: `CAND-128` (Protocol Engineer (Rust, Go, Move), Stader Labs). AE-32: **HIT** (rank 1), score 0.964.
- Top-1: `CAND-128` Protocol Engineer (Rust, Go, Move) (score 0.964, margin 0.000). Must-have cov hired/top1: 0.67/0.67.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P29 — Senior Fund Accounting Manager
- Ground truth: `CAND-129` (Fund Accounting Supervisor (Financial Reporting), Bank of New York). AE-32: **HIT** (rank 1), score 0.974.
- Top-1: `CAND-129` Fund Accounting Supervisor (Financial Reporting) (score 0.974, margin 0.000). Must-have cov hired/top1: 0.00/0.00.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.

## P30 — Sales Manager HK
- Ground truth: `CAND-130` (Sales Lead, ConvaTec HK Limited). AE-32: **HIT** (rank 1), score 0.943.
- Top-1: `CAND-130` Sales Lead (score 0.943, margin 0.000). Must-have cov hired/top1: 0.11/0.11.
- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.


## Recommendations

| Priority | Issue | Proposed fix | Evidence | Effort |
|---|---|---|---|---|
| P0 | Must-have underweighting | Hybrid/filter by must-have coverage | Per-query misses/coverage gaps; hypothesis pending validation. | 2 |
| P0 | Extraction noise/missing skills | Stronger local model / second pass | Per-query misses/coverage gaps; hypothesis pending validation. | 3 |
| P1 | Keyword merge errors | Ontology + manual review | Per-query misses/coverage gaps; hypothesis pending validation. | 2 |
| P1 | Missing recruiter filters | Location/language/seniority/years filters | Per-query misses/coverage gaps; hypothesis pending validation. | 2 |
| P1 | Reconstruction not ranking-aware | Sentence embeddings/cross-encoder | Per-query misses/coverage gaps; hypothesis pending validation. | 3 |
| P2 | Small/labelled set growing | Collect more labelled pairs, learning-to-rank | Per-query misses/coverage gaps; hypothesis pending validation. | 4 |
| P2 | Domain/years not modelled | Structured features and calibration | Per-query misses/coverage gaps; hypothesis pending validation. | 2 |
| P2 | Score interpretability | Evidence spans and calibrated reasons | Per-query misses/coverage gaps; hypothesis pending validation. | 2 |

## Limitations

- n=30 labelled queries with one relevant CV per JD; labels may be noisy.
- Hired candidate not necessarily best on paper.
- No salary/notice/location/language hard filters in baseline.
- LLM extraction noise and PDF truncation may drop evidence.
- Keyword clustering heuristic; over/under-merging possible.
- AE trained on small corpus and optimises reconstruction, not ranking.
- IDF fit on training corpus only (feedback fix); tie-break by deterministic hash (feedback fix).
- Random baseline ~10/N; CIs wide with small n; no significance claims.
