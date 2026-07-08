# Deployment Runbook

## Local Demo

```powershell
cd C:\Users\FL_LPT-823\Downloads\COMPANY_RAG\COMPANY_RAG
python -m pip install -r requirements.txt
python evaluate.py --fast --no-llm
python finance_rag_system.py
```

## API Demo

```powershell
uvicorn app:app --host 0.0.0.0 --port 8000
```

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/ready
Invoke-RestMethod http://localhost:8000/v1/query `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"query":"Calculate Amazon net sales growth from 2021 to 2022.","company":"AMAZON","include_context":true}'
```

## Full LLM Demo

Set `.env`:

```text
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4.1-mini
GROQ_API_KEY=...
GROQ_MODEL=llama-3.3-70b-versatile
```

OpenAI is the primary provider. Groq is the OpenAI-compatible fallback when
OpenAI quota, rate limit, auth, or provider errors prevent completion.

Run:

```powershell
python evaluate.py --verbose
python finance_rag_system.py
```

## Production Deployment Shape

Recommended services:

- API service: FastAPI or similar
- Worker service: ingestion, parsing, embedding, evaluation
- Storage: object storage for PDFs and exported reports
- Database: Postgres for tenants, users, documents, metrics, audit logs
- Vector store: pgvector, Qdrant, Weaviate, Pinecone, or FAISS for small deployments
- Queue: Redis Queue, Celery, or managed cloud queue
- Auth: enterprise SSO
- Observability: metrics, logs, traces, cost dashboards

## Scaling Milestones

Phase 1:

- Single-tenant internal demo
- Manual PDF upload
- Evaluation benchmark
- Deterministic finance calculations

Phase 2:

- Web UI
- SEC EDGAR ingestion
- Excel export
- Saved reports
- Source-highlighted citations

Phase 3:

- Multi-tenant SaaS
- SSO and RBAC
- Admin dashboard
- Audit logs
- Usage billing

Phase 4:

- Private cloud deployments
- Customer-specific connectors
- SLA and support
- Compliance package

## Kubernetes

Baseline manifests are available in:

```text
k8s/finance-rag-api.yaml
```

They include:

- ConfigMap
- API Deployment
- ClusterIP Service
- HorizontalPodAutoscaler
- Secret reference for provider keys
- PVC mount placeholder for shared filings

Production clusters should replace the local PVC with managed shared storage or object-storage-backed ingestion.
The baseline manifest disables CPU cross-encoder reranking (`RERANKER_ENABLED=false`) for lower latency. Enable it only on GPU-capable nodes or move reranking to a dedicated model service.

## Million-User Production Architecture

For high traffic, do not run this as one Python process with local disk as the only state. Use:

- Load balancer in front of multiple `app.py` API replicas
- Separate ingestion workers for PDF parsing, table extraction, embeddings, and evaluation
- Shared object storage for PDFs and exported reports
- Postgres for tenants, users, documents, jobs, metrics, citations, and audit logs
- Redis for request caching and job state
- Queue system such as Celery, RQ, or a managed cloud queue
- Managed vector database for large corpora
- GPU-backed reranker or dedicated model service for high-quality reranking without CPU API latency
- Autoscaling based on request latency and queue depth
- Centralized logs, metrics, traces, and cost monitoring
