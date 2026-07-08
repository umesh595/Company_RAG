# Finance RAG Intelligence

Auditable financial question-answering over SEC filings and annual reports.

This project is designed as the foundation for an enterprise finance intelligence product: it answers exact metric, ratio, growth, comparison, and qualitative questions with retrieved source evidence and deterministic financial calculations.

## What It Does

- Loads financial PDFs from `pdfs/`
- Parses page text, SEC sections, and tables
- Builds BM25 keyword indexes for exact financial values
- Optionally builds FAISS semantic indexes for conceptual questions
- Optionally uses a cross-encoder reranker for better retrieval quality
- Uses deterministic Python calculations for finance math
- Uses OpenAI or Groq only for final natural-language synthesis when available
- Runs without an LLM in context-only mode for quota-free testing
- Provides a benchmark suite in `evaluation_questions.json`

## Current Dataset

The included demo dataset contains:

- Adobe 2021 10-K
- Adobe 2022 10-K
- Amazon 2021 10-K
- Amazon 2022 10-K

Add more annual reports by dropping PDFs into `pdfs/` using a name like:

```text
COMPANY_2023_10K.pdf
```

## Quick Start

```powershell
cd C:\Users\FL_LPT-823\Downloads\COMPANY_RAG\COMPANY_RAG
python -m pip install -r requirements.txt
```

Optional LLM setup:

```powershell
copy .env.example .env
```

Then edit `.env`. If both keys are set, OpenAI is tried first and Groq is used
as the fallback when OpenAI quota, rate limit, auth, or provider errors occur.

```text
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4.1-mini
GROQ_API_KEY=...
GROQ_MODEL=llama-3.3-70b-versatile
```

## Test Commands

Compile check:

```powershell
python -m py_compile finance_rag_system.py test_finance_rag.py run_tests.py evaluate.py
```

Unit tests:

```powershell
python test_finance_rag.py
```

Fast benchmark without OpenAI quota:

```powershell
$env:PYTHONIOENCODING='utf-8'
python evaluate.py --fast --no-llm
```

Expected result:

```text
RESULTS: 15/15 passed (100.0%) skipped=0
```

Full benchmark after OpenAI quota is restored:

```powershell
python evaluate.py --verbose
```

Interactive CLI:

```powershell
python finance_rag_system.py
```

Start the production API:

```powershell
uvicorn app:app --host 0.0.0.0 --port 8000
```

Check API health:

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/ready
```

Ask a question through the API:

```powershell
Invoke-RestMethod http://localhost:8000/v1/query `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"query":"What percentage of Amazon revenue came from AWS in 2022?","company":"AMAZON","year":2022,"include_context":true}'
```

Docker:

```powershell
docker compose up --build
```

Latency tuning:

```text
RERANKER_ENABLED=true   # highest retrieval quality, slower on CPU
RERANKER_ENABLED=false  # faster API/demo mode; recommended for CPU-only replicas
```

For enterprise traffic, keep reranking as a separate GPU-backed service or use a smaller reranker model through `RERANKER_MODEL`.

## Demo Questions

```text
What was Adobe's total revenue in fiscal year 2022?
What was Adobe's gross profit margin in fiscal 2022?
What percentage of Amazon's revenue came from AWS in 2022?
Calculate Adobe's revenue growth from fiscal 2021 to fiscal 2022.
Calculate Amazon's net sales growth from 2021 to 2022.
How many employees does Amazon have in 2022?
What are Adobe's main risk factors?
compare: What was operating income and margin in fiscal 2022?
```

## Architecture

```text
PDFs
  -> pdfplumber parser
  -> page / section / table chunks
  -> BM25 indexes per company-year
  -> optional FAISS semantic index
  -> query classifier
  -> metadata/year router
  -> table-preserving retrieval
  -> optional reranker
  -> deterministic financial calculator
  -> optional LLM synthesis
  -> citation and number verification
```

## Production Notes

- `.env`, caches, and Python bytecode are ignored by `.gitignore`.
- `pdfs/.cache` is regenerated automatically and should not be shipped as source.
- OpenAI quota problems do not block deterministic benchmark testing.
- `app.py` exposes stateless FastAPI endpoints that can be replicated horizontally behind a load balancer.
- For million-user scale, move ingestion/index building to workers and use shared object storage, a shared database, and a production vector store.
- CPU-only cross-encoder reranking is the main latency hotspot; use `RERANKER_ENABLED=false` for fast replicas or deploy reranking on GPU.
- For enterprise deployment, see `ENTERPRISE_SCALING_PLAN.md`.

## Product Positioning

This should be sold as:

```text
Auditable financial intelligence over filings, annual reports, earnings transcripts, board packs, and internal finance documents.
```

Primary buyers:

- CFO teams
- FP&A teams
- Investor relations
- Credit and risk teams
- Audit and compliance teams
- Investment research teams
- Consulting and due diligence teams
