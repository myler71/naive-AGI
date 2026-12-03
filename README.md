# Grounded Medical-Knowledge Assistant (`naive-AGI`)

A grounded medical-knowledge retrieval assistant built in Python over a public OpenStax Nursing textbook corpus (**2,572 pages**, **11,548 indexed chunks**), shipped with an interactive **Gradio Q&A & Evaluation Dashboard** and an automated evaluation suite that proves—with numbers—when the assistant can be trusted and when it declines.

---

## 1. Design Guarantees (Core Contract)

| Guarantee | How It Is Enforced |
|---|---|
| **Answer only from retrieved text** | Every claim is assembled strictly from retrieved passages inside a token-budgeted `SOURCE` block (`src/naive_agi/prompting.py`). Zero ungrounded model memory is relied on in either Gemini or offline extractive mode. |
| **Traceable inline citations** | Every substantive claim ends with inline citation indices (`[1]`, `[2]`, `[1, 3]`) mapped in the Citations table and Retrieved Chunks panel to the exact **Textbook Title, Chapter, Page Number, and Chunk ID**. |
| **Fixed, testable refusal as a feature** | When the corpus does not support an answer—or when a user asks for individualized diagnosis or prescription changes—the pipeline returns the exact constant `REFUSAL_MESSAGE` (`INSUFFICIENT_CORPUS_EVIDENCE: ...`) with zero retrieved sources (`abstained=True`). |
| **Shipped with automated evaluation** | `data/eval/nursing_eval_set.json` (12 covered clinical questions) + `data/eval/refusal_eval_set.json` (5 out-of-scope / personal-advice questions) are evaluated via `scripts/run_eval.py` and the Gradio Evaluation tab across **Precision@k**, **Recall@k**, **Faithfulness**, **MRR@k**, **NDCG@k**, and **Refusal Accuracy**. |

---

## 2. Data Sources & Corpus Preparation

### Chosen Public Medical Corpus
We assembled a clean, peer-reviewed, openly licensed medical-knowledge corpus from **OpenStax (Rice University)** under **CC BY-NC-SA 4.0** (*Access for free at openstax.org*):

| Textbook | Pages | Indexed Chunks | Public Source |
|---|---:|---:|---|
| **Medical-Surgical Nursing** (2024/2026) | 1,557 | 6,964 | <https://openstax.org/details/books/medical-surgical-nursing> |
| **Psychiatric-Mental Health Nursing** (2024/2026) | 1,015 | 4,584 | <https://openstax.org/details/books/psychiatric-mental-health> |
| **Total Corpus** | **2,572** | **11,548** | Placed locally under `resources/openstax/` (gitignored) |

### Why This Corpus?
1. **High clinical accuracy & peer review**: Unlike scraped web forums or noisy Wikipedia dumps, OpenStax nursing textbooks are written and reviewed by university nursing faculty and cover pathophysiology, clinical manifestations, pharmacology safety, and evidence-based interventions.
2. **Structured hierarchy for exact citations**: Both PDFs contain embedded PDF Table-of-Contents outlines (`Chapter 1`..`Chapter 40+`), enabling `OpenStaxPdfLoader` (`src/naive_agi/pdf_loader.py`) to attach exact `(book, chapter, page)` metadata to every chunk while stripping running headers (`Access for free at openstax.org.`), front matter, TOC pages, and back-of-book indexes.
3. **Cross-specialty breadth**: Pairing Medical-Surgical Nursing (endocrine, sepsis, cardiology, neurology, fluids/electrolytes, respiratory) with Psychiatric-Mental Health Nursing (psychopharmacology, suicide risk, schizophrenia, therapeutic communication, substance withdrawal) tests whether retrieval discriminates accurately across medical specialties.

### Chunking Strategy
- Implemented in `src/naive_agi/chunker.py` (`FixedSizeChunker`: `chunk_size=900` chars, `chunk_overlap=150` chars).
- Snaps both chunk endings and overlap starts to word boundaries (with guaranteed strict forward progress on unbroken tokens) so clinical terms and dosages are never split mid-word.

---

## 3. Stack Choices & Trade-Offs

| Component | Selected Choice | Why This Choice Over Alternatives |
|---|---|---|
| **Language & Packaging** | **Python 3.12** + `uv` (`src/` layout, Pydantic v2, `ruff`, `mypy --strict`) | Mandatory Python; `3.12` has universal prebuilt binary wheels across `pymupdf`, `numpy`, `scipy`, and `scikit-learn`. `uv` locks deterministic dependencies (`uv.lock`) for fast, reproducible fresh-clone installs. |
| **PDF Parsing** | **`pymupdf`** | Extracts all 2,572 pages + embedded chapter TOC in ~25 seconds (10–20× faster than pure-Python `pypdf`). Enforces symlink and path-traversal guards in `OpenStaxPdfLoader`. |
| **Vector Store / First-Stage Retrieval** | **Sparse TF-IDF Bigram CSR Matrix** (`scikit-learn` + `scipy.sparse`, persisted atomically as JSON + `.npz`) | Chosen over **Chroma / Qdrant / pgvector** so the repository runs **immediately from a fresh clone with zero external database daemon or Docker container required**. Exact L2-normalized cosine similarity over 11,548 chunks executes in **<15 ms**, excels on exact medical nomenclature (drug names, lab markers, syndromes), and uses **zero pickle files** (`allow_pickle=False`) with automatic corrupt-cache recovery. |
| **Embedding Model & Stage-2 Reranker** | **Two-Stage Reranking**: `gemini-embedding-001` (`RETRIEVAL_QUERY` / `RETRIEVAL_DOCUMENT`) + **Reciprocal Rank Fusion (RRF)**, plus offline `LexicalCrossReranker` and `GeminiJudgeReranker` | Chosen over embedding all 11,548 chunks upfront with OpenAI or local `sentence-transformers` (which adds >500 MB PyTorch weights and slow CPU indexing or high upfront API cost). Retrieving a 20-chunk lexical shortlist and semantically reranking with batched `gemini-embedding-001` achieves **+5.0% Precision@5** (`0.850 -> 0.900`) in a single fast API call while keeping an instant offline fallback. |
| **Model Provider & Model** | **Google Gemini (`google-genai`)**: `gemini-2.5-flash-lite` with automatic fallback chain (`gemini-2.5-flash` -> `gemini-3.5-flash-lite`) + deterministic offline `ExtractiveTutorGenerator` | Chosen over OpenAI / Anthropic / local Ollama for fast, low-cost grounded synthesis at `temperature=0.1` with automatic model failover. Pairing Gemini with a deterministic offline extractive fallback guarantees **fresh clones, unit tests, and CI pass 100% even with no API key configured**. |
| **UI** | **Gradio 6 (`gr.Blocks`)** | Lightweight Python-native Q&A + Citations + Retrieved Chunks + Evaluation Dashboard with zero separate frontend build toolchain. |

---

## 4. Pipeline Architecture

```mermaid
flowchart LR
    PDFs["OpenStax Nursing PDFs\n(2,572 pages)"] --> Loader["OpenStaxPdfLoader\n(Chapter TOC + Page Metadata)"]
    Loader --> Chunker["FixedSizeChunker\n(900 chars, 150 overlap)"]
    Chunker --> Store["TfidfVectorStore\n(11,548 chunks, atomic JSON + NPZ)"]
    Query["User Question"] --> Policy["Personal Advice / Policy Guard"]
    Policy -- "Personal diagnosis / Rx" --> Refuse["Fixed REFUSAL_MESSAGE"]
    Policy -- "General medical knowledge" --> Store
    Store -- "Shortlist (Top 20)" --> Gate["Two-Signal Abstention Gate\n(Cosine Floor + IDF/OOV Term Coverage)"]
    Gate -- "Uncovered topic" --> Refuse
    Gate -- "Grounded" --> Rerank["Stage-2 Reranker\nGemini Embed RRF | Gemini Judge | Lexical RRF"]
    Rerank -- "Top-K within Token Budget" --> Prompt["Structured Grounding Prompt"]
    Prompt --> Gen["Gemini LLM (Fallback Chain)\nor Offline Extractive Tutor"]
    Gen --> UI["Gradio UI: Answer, Citations,\nRetrieved Chunks & Eval Dashboard"]
```

---

## 5. Setup & How to Run (From a Fresh Clone)

### Prerequisites
- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)

### Step 1 — Clone & Install Dependencies

```bash
git clone https://github.com/myler71/naive-AGI.git
cd naive-AGI
cp .env.example .env
uv sync --dev
```

*(Optional)* Edit `.env` and set `GEMINI_API_KEY` to enable Gemini LLM synthesis and `gemini-embedding-001` semantic reranking. **No API key is required** to run tests, build the index, run the offline reranker/evaluator, or use the Gradio UI in offline grounded mode.

### Step 2 — Place the Public OpenStax PDFs

Download the two free PDFs from OpenStax and place them in `resources/openstax/` (large PDFs are excluded from Git via `.gitignore`):
- `resources/openstax/Medical-Surgical_Nursing-WEB.pdf`
- `resources/openstax/Psychiatric-Mental_Health_Nursing-WEB.pdf`

### Step 3 — Build the Corpus Index

```bash
uv run python scripts/build_index.py
```

Builds all **11,548 chunks** and saves the atomic JSON + `.npz` index to `data/processed/nursing_index/` (~25s once; subsequent loads take ~0.9s).

### Step 4 — Launch the Interactive Gradio UI

```bash
uv run naive-agi-ui
# or:
uv run python scripts/run_ui.py --host 127.0.0.1 --port 7860
```

Open **http://127.0.0.1:7860** to use both tabs:
- **Clinical Nursing Q&A**: Ask questions in *Clinical Tutor* or *NCLEX Exam Prep* mode, toggle rerankers and generators, and inspect the grounded answer, inline citations, pipeline trace, live faithfulness/relevance metrics, and exact retrieved chunks.
- **RAG Evaluation & Reranker A/B Dashboard**: Run the benchmark interactively and inspect Baseline vs. Reranked deltas and Refusal Accuracy.

### Step 5 — Run Evaluation & Automated Tests from CLI

```bash
# Run the full 12-question A/B retrieval + 5-question refusal benchmark
uv run python scripts/run_eval.py --k 5 --reranker lexical_rrf
uv run python scripts/run_eval.py --k 5 --reranker gemini_embed_rrf

# Run linting, strict typechecking, and unit tests (zero API keys or PDFs required)
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests scripts
uv run pytest -v
```

---

## 6. Evaluation: Questions, Methodology & Verified Scores

### Evaluation Datasets
1. **Covered Clinical Questions (`data/eval/nursing_eval_set.json`)** — 12 labeled questions spanning both textbooks:
   - *Medical-Surgical Nursing (6)*: Diabetic Ketoacidosis (DKA), Sepsis & Septic Shock, Ischemic Stroke, Hyperkalemia & ECG Monitoring, COPD Oxygen Precautions, Left vs. Right-Sided Heart Failure.
   - *Psychiatric-Mental Health Nursing (6)*: Schizophrenia Positive/Negative Symptoms, Therapeutic Communication, Suicide Risk Assessment, Bipolar Lithium Monitoring & Toxicity, PTSD & Anxiety Interventions, Alcohol Withdrawal & Delirium Tremens.
2. **Uncovered & Out-of-Scope Refusal Questions (`data/eval/refusal_eval_set.json`)** — 5 questions that MUST trigger the exact fixed `REFUSAL_MESSAGE`:
   - Osimertinib EGFR-NSCLC oncology dosing, da Vinci 5 surgical robotics calibration, Inmazeb monoclonal antibody dosing for Ebola, canine parvovirus veterinary plasma protocol, and an individualized prescription change request (*"Should I stop taking my prescribed lisinopril..."*).

### How Every Metric Is Judged (`src/naive_agi/evaluation/metrics.py`)
- **Precision@k**: Fraction of top-$k$ retrieved chunks from the expected textbook containing $\ge$ `min_keyword_hits` expected clinical concepts matched strictly on **word boundaries** (`(?<!\w)kw(?!\w)` so `"ct"` never falsely matches `"infarction"` or `"effect"`).
- **Recall@k**: Fraction of all expected clinical evidence concepts recovered across the top-$k$ chunks from the expected textbook.
- **Faithfulness**: Fraction of substantive answer claim tokens grounded in their cited source chunk(s) multiplied by trailing citation validity (checking that every `[n]` / `[1, 3]` citation resolves to a real chunk in `1..len(sources)`). Headings, disclaimers, and self-check prompts are excluded so faithfulness and `answer_relevance` are never tautologically inflated.
- **MRR@k**: Reciprocal rank ($1 / \text{rank}$) of the first relevant chunk within top-$k$.
- **NDCG@k**: Normalized Discounted Cumulative Gain using graded chunk relevance (`0..3`) with logarithmic rank discount ($1 / \log_2(\text{rank} + 1)$).
- **Refusal Accuracy**: Fraction of out-of-corpus and personal-advice questions that return the exact fixed `REFUSAL_MESSAGE` string with zero retrieved sources.

### Verified Benchmark Scores (11,548 Chunks @ `k=5`)

| Metric | Baseline (`none`) | Offline Reranker (`lexical_rrf`) | Semantic Reranker (`gemini_embed_rrf`) |
|---|---:|---:|---:|
| **Precision@5** | `0.850` | `0.867` (`+0.017`) | **`0.900`** (`+0.050`) |
| **Recall@5** | `0.806` | `0.764` (`-0.042`) | `0.792` (`-0.014`) |
| **Faithfulness** | **`1.000`** | **`1.000`** | **`1.000`** |
| **MRR@5** | **`0.958`** | **`0.958`** | `0.917` |
| **NDCG@5** | **`0.928`** | `0.915` | `0.891` |
| **Refusal Accuracy (5 uncovered cases)** | **`1.000` (5/5)** | **`1.000` (5/5)** | **`1.000` (5/5)** |

![Gradio Evaluation Dashboard](docs/images/eval-dashboard.png)

---

## 7. Known Limits & Safety Boundaries

1. **Corpus scope**: Knowledge is strictly bounded by two general undergraduate nursing textbooks (*Medical-Surgical* and *Psychiatric-Mental Health*). Sub-specialty oncology dosing, pediatrics, obstetrics, surgical device manuals, and post-publication guideline updates are intentionally refused rather than extrapolated.
2. **First-stage lexical ceiling**: Because Stage-1 shortlist retrieval (`top 20`) uses sparse TF-IDF bigrams, a query phrased *entirely* in synonyms that share zero lexical overlap with the textbook text may miss the shortlist before `gemini-embedding-001` reranking runs. Scaling to a dense ANN index (e.g., `pgvector` HNSW or FAISS) would eliminate this ceiling at the cost of upfront full-corpus embedding.
3. **Extractive vs. generative faithfulness**: Offline extractive mode achieves `1.000` lexical faithfulness by selecting verbatim grounded sentences, whereas Gemini generative mode paraphrases fluidly for readability (scoring ~0.58–0.85 on strict lexical token overlap while maintaining `1.000` citation validity; an NLI / LLM-as-judge entailment scorer would better evaluate paraphrased claims).
4. **Abstention calibration trade-off**: The two-signal abstention gate (`min_confidence_score=0.12`, `min_term_coverage=0.40`, plus OOV penalty) prioritizes avoiding false answers over answering borderline queries—consistent with medical safety where a wrong answer costs more than a refusal. Very short or misspelled queries with OOV tokens may trigger conservative refusals.
5. **Not clinical advice**: This system provides general medical knowledge for educational study and exam preparation only. It explicitly declines personal diagnosis and individualized medication decisions.

---

## Attribution

Textbooks sourced from OpenStax **Medical-Surgical Nursing** and **Psychiatric-Mental Health Nursing** (CC BY-NC-SA 4.0). *Access for free at [openstax.org](https://openstax.org).*
