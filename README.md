# HKMA Regulatory Knowledge Assistant

### Evidence-grounded regulatory research with built-in AI governance

## Project Overview

An AI-powered regulatory knowledge assistant for interpreting, connecting and applying Hong Kong Monetary Authority (HKMA) supervisory requirements. It combines regulatory document search, multi-step analysis, source citations and runtime governance in one Streamlit application.

The project addresses a common challenge in banking risk management: regulatory requirements are distributed across multiple supervisory documents, making it time-consuming to identify relevant provisions and understand their implications for credit risk management.

The assistant retrieves relevant clauses, checks the evidence, generates a source-grounded analysis, validates the answer and displays a PASS, WARNING or BLOCK decision. It supports research and professional judgement; formal decisions require human review of the applicable HKMA materials.

## How It Works

1. Screen the question for sensitive information, instruction overrides and requests for formal decisions before any external API call.
2. Search the indexed HKMA documents using Qwen embeddings, BM25, reciprocal rank fusion and optional Qwen reranking. DeepSeek plans supplementary queries and checks for evidence gaps.
3. Validate retrieved clauses against the registered HKMA source inventory and flag unverified document status or incomplete coverage.
4. Generate an integrated analysis that distinguishes regulatory facts, professional inferences and practical recommendations.
5. Check citation references and run an advisory DeepSeek claim review. Rule-based controls decide PASS, WARNING or BLOCK; BLOCK withholds the answer.
6. Display the answer, source links and governance report. Store a sanitized local audit record with the request ID, decision and finding codes.

## Key Features

- **Hybrid Retrieval:** Combines Qwen semantic embeddings with BM25 keyword search.
- **Reciprocal Rank Fusion (RRF):** Integrates semantic and keyword retrieval rankings.
- **AI Reranking:** Uses Qwen reranking to prioritize relevant regulatory passages.
- **Multi-step Regulatory Analysis:** Uses DeepSeek to decompose questions, assess evidence coverage and synthesize responses.
- **Traceable Citations:** Links generated answers to retrieved HKMA supervisory sources.
- **Incremental Indexing:** Reuses unchanged document embeddings to reduce processing costs.
- **Interactive Interface:** Streamlit application with retrieval diagnostics and source inspection.
- **AI Governance:** Input, evidence and answer controls with rule-based PASS / WARNING / BLOCK decisions.
- **Governance Report:** Shows the decision and specific flags alongside the sources; BLOCK withholds the generated answer.
- **Sanitized Audit:** Local JSONL records contain a request ID, decision, model/index versions, source IDs and finding codes. Questions, answers and excerpts are excluded.

## Run the Project

The application reads its vector index from `data/index.json` in this repository. Keep it beside `app.py` when running the project locally. The index schema and embedding settings are defined in `app.py`.

Install `requirements.txt`, configure `DASHSCOPE_API_KEY` and `DEEPSEEK_API_KEY` as server environment variables or Streamlit secrets, then run `python -m streamlit run app.py`. Never put keys in the user interface.

Run `python evaluation.py` for the offline governance smoke benchmark. Its 11 labelled, synthetic cases check decision rules and audit redaction. They do not measure retrieval recall, citation support accuracy or real-world regulatory reasoning. Add independently reviewed real questions and evidence labels before using benchmark results as quality claims.

The source inventory has no live document-status verification fields, so answers receive a `CURRENCY_UNVERIFIED` warning. A source clears that flag when its `document_status` is `current` and `status_verified_at` records a check of the official HKMA record within 30 days. Human review remains necessary for applicability and subsequent amendments.

## Regulatory Coverage

The knowledge base covers 16 HKMA supervisory documents and circulars, including topics related to:

- Credit risk governance and approval
- Credit administration and portfolio monitoring
- Problem credit management
- Credit card operations
- Loan classification and provisioning
- Consumer credit data
- Stress testing and personal lending

## Technology Stack

| Component | Technology |
|---|---|
| Application | Python, Streamlit |
| Document Processing | PyMuPDF, LangChain |
| Semantic Retrieval | Qwen text-embedding-v4 |
| Keyword Retrieval | BM25 |
| Rank Fusion | Reciprocal Rank Fusion |
| Reranking | Qwen3-Rerank |
| Language Model | DeepSeek |
| Storage | Local JSON vector index |
| Governance and audit | Python rules, DeepSeek claim review, local JSONL |

## Example Use Case

**Question:**

How should a Hong Kong bank respond to increasing credit card delinquency when its NPL ratio remains stable?

**Analysis Objectives:**

1. Identify relevant HKMA supervisory requirements.
2. Connect credit monitoring, problem credit management and loan classification.
3. Assess potential early-warning indicators.
4. Develop practical credit risk management recommendations.
5. Distinguish regulatory obligations from professional analytical inferences.

## Project Purpose

An independent applied AI project combining retail credit risk management expertise with document retrieval, regulatory reasoning and AI governance.

The project explores how generative AI can improve regulatory knowledge accessibility, analytical efficiency and evidence traceability in banking risk management.

## Limitations

This application is a research and demonstration project. AI-generated interpretations require human verification against applicable and current HKMA supervisory materials, particularly for compliance decisions.

Regex input checks can miss names, unusual account formats, confidential text and sophisticated prompt injection. The DeepSeek claim review shares potential blind spots with the generator; `SUPPORTED` is an advisory classification. The offline benchmark does not exercise live Qwen or DeepSeek APIs. Live retrieval, model response quality, latency and API cost require testing with configured credentials and `data/index.json`.

`data/audit.jsonl` is ignored by Git and stores metadata only. Local files on ephemeral deployments, including Streamlit Community Cloud, may disappear between restarts. A production audit trail needs controlled persistent storage, retention rules and access control. A write failure is shown in the interface.
