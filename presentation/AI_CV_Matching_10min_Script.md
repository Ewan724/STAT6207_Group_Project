# AI CV Matching — 10-minute presentation script

**Deck:** `AI_CV_Matching_Presentation.pptx`  
**Format:** 12 main slides + 3 appendix slides  
**Target:** 9:45–10:00 at a measured pace (about 120–130 words per minute, including pauses)  
**Cues:** **[pause]** = hold for one beat · **[click]** = advance slide · **bold** = stress the number or phrase  
**Word count:** ~1,160 spoken words — about 9:40 at 120 wpm, leaving roughly 20 seconds for slide changes and pauses.

> Delivery note: the story is “a good baseline, an honest negative result, and a clear next step.” Do not apologise for the autoencoder result. The audit and the negative result are the contribution.

---

## Timing overview

| Time | Slide | Section | Seconds |
|---|---|---|---|
| 0:00–0:40 | 1 | Title and hook | 40 |
| 0:40–1:35 | 2 | The brief | 55 |
| 1:35–2:35 | 3 | Evaluation design | 60 |
| 2:35–3:30 | 4 | Six-step pipeline | 55 |
| 3:30–4:15 | 5 | Extraction and canonicalisation | 45 |
| 4:15–5:00 | 6 | The pre-registered model | 45 |
| 5:00–6:05 | 7 | Headline result | 65 |
| 6:05–6:50 | 8 | Rank distribution | 45 |
| 6:50–7:50 | 9 | Error analysis | 60 |
| 7:50–8:40 | 10 | Audit and limits | 50 |
| 8:40–9:30 | 11 | Recommendations | 50 |
| 9:30–10:00 | 12 | Conclusion and questions | 30 |

**If you are running long:** shorten slide 5 to the 94.5% grounding number and slide 8 to the median-rank sentence. Protect slides 7, 9, and 11.

---

## Slide 1 — Title (0:00–0:40)

**[click]** Good morning. Our project asks a simple question: given a job description, can we rank **130 anonymised CVs** and put the right person in the top ten — with a reason a recruiter can check?

We built a fully local, leakage-audited baseline for Second Talent's AI shortlisting brief. Everything you will see runs on a laptop, with no external APIs.

And we will be honest up front: the model we pre-registered **did not win**. The interesting part is why. **[pause]**

---

## Slide 2 — The brief (0:40–1:35)

**[click]** The brief is clear. Second Talent places tech talent, and **70 to 80 percent** of their roles are technical. Recruiters match CVs by hand today. They want a ranked shortlist that an experienced recruiter would agree with — decision support, **not an auto-hire button**.

Our deliverables were three: prepare the data, write the matching guide, and build a baseline with a test showing how often it picks the right person.

The target was 100 to 200 JDs and about **50 labelled pairs**. We had **30 pairs**, so we treat this as a small-n baseline, not a production claim. Out of scope: live HRIS integration, unmasked PII, unauthorised scraping, and sales roles.

---

## Slide 3 — Evaluation design (1:35–2:35)

**[click]** Before modelling, we fixed the evaluation. We had 100 pool CVs and 50 unlabelled JDs. Five JDs were near-duplicates of our test JDs, so we removed them. That leaves **145 training documents**.

The 30 labelled PDFs each contain a JD and the hired CV, split at a literal marker. The hired CVs are **separate candidates** — they never enter the training pool. So for each query we rank **130 candidates**: 100 pool CVs plus 30 hired CVs.

One relevant CV per JD makes **Recall@10** the headline. With n=30, the intervals are wide, and we make no significance claims.

One JD, **P08**, has no exact cluster match after training-only canonicalisation. We flag that rather than hide it. **[pause]**

---

## Slide 4 — Six-step pipeline (2:35–3:30)

**[click]** The pipeline has six steps, and every step is auditable.

Parse and mask: split the PDFs, strip headers, mask PII, and record a SHA-256 for each file.

Extract: a local qwen3.5 model returns schema-constrained JSON. Every keyword must be grounded in the source text.

Canonicalise: aliases and clustering turn **3,123 raw terms** into **309 canonical clusters**.

Represent: each document becomes a weighted keyword vector — must-haves **3.0**, tools and skills **2.0**, context **0.5**.

Embed: a **32-dimensional autoencoder** compresses that vector. Then rank: cosine similarity, top ten, with must-have coverage and gaps as the reason.

The guardrail is that IDF, clusters, and the autoencoder are fit on training documents only.

---

## Slide 5 — Extraction and canonicalisation (3:30–4:15)

**[click]** Two quality checks matter.

First, extraction is grounded: across **210 documents** and **6,413 terms**, **94.5 percent** of extracted keywords appear in the source text, and every JSON response was valid. JD grounding is lower — **87.4 percent** — because job descriptions are messier prose.

Second, canonicalisation is deliberate. We use a curated alias table — JS becomes JavaScript, GCP becomes Google Cloud Platform — and split rules so Java never merges with JavaScript, or SQL with NoSQL.

The result is **309 clusters** with **0.77 coherence**. This is not a perfect ontology, but it is inspectable and reproducible.

---

## Slide 6 — The pre-registered model (4:15–5:00)

**[click]** The primary model was fixed **before** we looked at held-out recall. It is a 32-dimensional autoencoder: **309 inputs**, down to 256, 64, a **32-dimensional bottleneck**, then back up.

It is trained to reconstruct the weighted keyword vector. On 21 validation documents, reconstruction MSE is **0.0026**. We then L2-normalise the bottleneck and rank by cosine similarity.

Ties are broken by an **MD5 hash** of the CV ID, not by ID order. That matters: the old lexicographic tie-break would have inflated the lexical baselines by one hit each.

Pre-registering M3 stopped us from switching models after seeing the test set.

---

## Slide 7 — Headline result (5:00–6:05)

**[click]** Here is the headline. The pre-registered AE-32 puts **13 of 30** hired CVs in the top ten. That is **Recall@10 of 43.3 percent**, with a 95 percent bootstrap interval from **26.7 to 60.0**.

Random expectation is 10 out of 130, or **7.7 percent**, so the model is about **5.6 times random**. That is a real signal. **[pause]**

But it is not the best model. TF-IDF gets **19 of 30 — 63.3 percent**. SVD-32 gets **20 of 30 — 66.7 percent**. Both simple baselines beat the autoencoder.

The exploratory hybrids do better still: AE plus role metadata gets **86.7 percent**, and the role-family heuristic gets **96.7 percent**. But those were added after the primary was fixed, so we do not use them for the headline.

This is a negative result, and we report it as one.

---

## Slide 8 — Rank distribution (6:05–6:50)

**[click]** The rank distribution shows why. For the AE, the **median hired CV sits at rank 11** — just outside the top ten. TF-IDF's median is **5.5**; SVD's is **7.5**.

The AE does have a shorter tail: its worst miss is rank **64**, versus 129 for TF-IDF and 96 for SVD. But a shorter tail does not help a recruiter who only reads ten CVs.

Only **5 of 30** hired CVs are ranked first by the AE, and **9 of 30** are in the top five. The problem is the central mass, not a few outliers.

---

## Slide 9 — Error analysis (6:50–7:50)

**[click]** So why did the autoencoder lose?

The objective is the first reason. It minimises reconstruction error, so it preserves what keywords co-occur — not what makes one candidate better than another.

The second reason is hard negatives. **Seven of the seventeen misses** are near-lookalikes: an HR officer ranked for a finance controller, an account manager for a product manager. Keyword overlap is high; the role is wrong.

The third reason is signal gaps. Five misses have low must-have coverage. Four look like label noise or recruiter context — the hired candidate was not the best on paper. And P08 has no mapped clusters at all, so its rank is content-blind.

A better compressor is not automatically a better ranker. **[pause]**

---

## Slide 10 — Audit and limits (7:50–8:40)

**[click]** We also audited the result. All **16 integrity checks** pass: zero ground-truth documents in training; IDF, clusters, and the autoencoder fit on training only; a fixed candidate pool of 130; and a hash tie-break.

The audit changes how you read two numbers.

First, the old lexicographic tie-break would have reported **20/30** for TF-IDF and **21/30** for SVD, instead of 19 and 20. We use the hash rule.

Second, on the **tech-only subset** — the brief's actual focus — the AE gets **3 of 14**, versus **7** for TF-IDF and **8** for SVD. So the negative result is not an artefact of non-tech roles.

With n=30, these intervals are wide. This is a baseline, not a production claim.

---

## Slide 11 — Recommendations (8:40–9:30)

**[click]** What would we ship next? **Not the AE as-is.**

The first priority is **must-have coverage**: filter or re-rank by the skills the JD marks as mandatory.

The second is **hard filters** — location, language, seniority, years — which the brief lists and our baseline deliberately left out.

The third is **better extraction**: a second pass or a stronger local model. Then a proper ontology review, and a **ranking-aware objective** — sentence embeddings or a cross-encoder — instead of reconstruction.

The ablation points the same way: role metadata is highly predictive. So the production baseline should combine **lexical similarity, must-have coverage, and role metadata**, with a recruiter in the loop.

That is a hybrid shortlist assistant, not a bigger autoencoder.

---

## Slide 12 — Conclusion (9:30–10:00)

**[click]** Three things to remember.

One: we delivered the brief end-to-end — data protocol, matching guide, baseline, evaluation, app, and a validation record.

Two: the pre-registered autoencoder is an **honest negative result** — 43.3 percent, better than random but worse than TF-IDF and SVD.

Three: the next win is **hybrid and human-in-the-loop**, not a bigger model.

The repository is reproducible end-to-end. Thank you — we are happy to take questions. **[pause]**

---

# Q&A bank

Use these short answers. Lead with the direct answer, then one supporting number.

### 1. “Why pre-register the autoencoder if TF-IDF wins?”
Because the brief asked for a baseline that learns from labelled pairs, and pre-registration prevents cherry-picking. We fixed M3 before seeing held-out recall. The negative result is more credible because we did not switch models afterwards.

### 2. “Why not report M4 or M6 as the headline?”
M4 and M6 were added after M3 was fixed. M6 is a coarse role-family heuristic — it uses the title, so it is optimistic and not a deployable ranking model. They are useful evidence that role metadata is predictive, not a headline result.

### 3. “Is 30 labelled pairs enough?”
For a production claim, no. It is enough to show the pipeline works end-to-end and to compare models descriptively. The confidence intervals are wide, and we make no significance claims. The next step is more labelled pairs, not more model tuning on 30.

### 4. “Why local qwen instead of Claude?”
Privacy and reproducibility. The brief's privacy rule says masked data must not leave Second Talent without approval. A local model keeps everything on the machine, and every response is cached by a SHA-256 of the prompt. It is a documented deviation from the plan's Claude example.

### 5. “What exactly is Recall@10?”
The share of queries where the hired CV appears anywhere in the top 10. There is one relevant CV per JD, so it is the natural headline. Random expectation is 10 out of 130, about 7.7 percent.

### 6. “What is wrong with P08?”
P08 is a Field Service Engineer. After training-only canonicalisation, none of its extracted terms map to a learned cluster, so its TF-IDF/SVD query vector is all-zero. Its rank is decided by the hash tie-break, not by content. We report it as a representation limitation, not model evidence.

### 7. “Did you tune on the test set?”
No. M3 was fixed by reconstruction validation before held-out recall was seen. M4–M6 are labelled exploratory and are not used for the headline. We also report the tech-only subset without changing the primary.

### 8. “Why use an autoencoder at all?”
To test whether a compressed, reconstruction-trained representation beats a simple lexical baseline. It did not. That is a useful negative result: it tells us the bottleneck preserves co-occurrence, not fine-grained must-have relevance.

### 9. “How are the shortlist reasons generated?”
They are evidence summaries: must-have coverage, missing must-haves, role family, and the score. They are not an explanation of the neural network's internal weights. That distinction is in the matching guide.

### 10. “What about salary, notice period, location, language?”
They are production hard filters, and the baseline deliberately excludes them to evaluate content matching. The recommendations put them in the “now” bucket.

### 11. “Why the hash tie-break?”
The old lexicographic tie-break ranked every `CAND-*` before every `CV-*`, which inflated M1 and M2 by one hit each. The MD5 hash is deterministic but ID-neutral. The audit records the counterfactual.

### 12. “Why sklearn rather than PyTorch?”
PyTorch training with `clip_grad_norm_` segfaulted in the environment. The sklearn implementation preserves the architecture, bottleneck, and reconstruction objective. It is documented in `VALIDATION.md`.

### 13. “What would you do with more data?”
Collect more recruiter-labelled pairs, then move to learning-to-rank or a cross-encoder. At 30 pairs, supervised fine-tuning would overfit.

### 14. “Is M6's 96.7 percent realistic?”
No. It is a coarse title-based heuristic and is optimistic. It shows that role family carries signal, but it is not a deployable model.

### 15. “How did you handle PII?”
Names, emails, phones, addresses, photos, and LinkedIn URLs are masked before any LLM call. The pipeline is local, and the manifest records a SHA-256 for each source PDF.

### 16. “What is the biggest risk?”
Treating the shortlist as a decision rather than a recommendation. The label is “hired,” which reflects recruiter context, budget, and availability — not necessarily the best candidate on paper. Human review is part of the design.

---

# Numbers cheat sheet

| Item | Value |
|---|---|
| Pool CVs | 100 |
| Labelled JD–CV pairs | 30 |
| Held-out GT JDs / hired CVs | 30 / 30 |
| Unlabelled JDs used for training | 45 (5 near-duplicates removed) |
| Training documents | 145 |
| Unique candidates ranked | 130 |
| Documents extracted | 210 |
| Extracted terms | 6,413 |
| Grounded rate | 94.5% (JD 87.4%, CV 95.8%) |
| Valid JSON | 100% |
| Raw keywords → clusters | 3,123 → 309 |
| Cluster singletons / coherence / silhouette | 20.7% / 0.769 / 0.378 |
| Autoencoder | 309 → 256 → 64 → 32 → 64 → 256 → 309 |
| AE training / validation rows | 124 / 21 |
| Validation MSE | 0.0026 |
| Held-out documents | 60 |
| M0 random | 1/30 · 3.3% |
| M1 TF-IDF | 19/30 · 63.3% |
| M2 SVD-32 | 20/30 · 66.7% |
| **M3 AE-32 (primary)** | **13/30 · 43.3% · 95% CI 26.7–60.0%** |
| M4 AE + metadata | 26/30 · 86.7% |
| M5 AE + must-have | 12/30 · 40.0% |
| M6 role heuristic | 29/30 · 96.7% |
| Random expectation | 10/130 · 7.7% |
| M3 median rank / Hit@1 / top-5 | 11 · 5/30 · 9/30 |
| Tech-only subset | M3 3/14 · M1 7/14 · M2 8/14 |
| Integrity checks | 16/16 |
| M3 miss taxonomy | 7 hard negatives · 5 low must-have · 4 label noise · 1 no signal |

---

# Presentation checklist

- [ ] Open the deck in presenter mode; confirm the speaker notes are visible.
- [ ] Have `VALIDATION.md` and `results/error_analysis.md` open in another window for Q&A.
- [ ] Say the headline number slowly: “thirteen of thirty — forty-three point three percent.”
- [ ] Do not call the result “bad.” Call it “a negative result that tells us where the signal is.”
- [ ] If asked for the single next step: “must-have coverage plus role metadata, validated on more labelled pairs.”
- [ ] End on the line: “A shortlist assistant, not an auto-hire button.”
