<div align="center">

<img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/FastAPI-0.111-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
<img src="https://img.shields.io/badge/LangGraph-Agentic_RAG-FF6B35?style=for-the-badge"/>
<img src="https://img.shields.io/badge/LLaMA_3.1_8B-Fine--tuned-8A2BE2?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Groq-Gemma2_9B-F55036?style=for-the-badge&logo=groq&logoColor=white"/>
<img src="https://img.shields.io/badge/Redis-Session_Store-DC382D?style=for-the-badge&logo=redis&logoColor=white"/>
<img src="https://img.shields.io/badge/ChromaDB-Vector_Store-1A1A2E?style=for-the-badge"/>
<img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge"/>

<br/><br/>

# 🏥 Agentic RAG Medical Assistant

### A production-grade, domain-expert AI medical assistant powered by a custom fine-tuned LLaMA 3.1 8B, LangGraph agentic orchestration, Corrective-RAG retrieval, and enterprise-ready safety guardrails.

<br/>

[**Live Demo**](#-quick-start) · [**Architecture**](#-system-architecture) · [**API Docs**](#-api-reference) · [**Fine-Tuning**](#-model-fine-tuning) · [**Roadmap**](#-roadmap)

<br/>

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Configuration Reference](#-configuration-reference)
- [API Reference](#-api-reference)
- [Model Fine-Tuning](#-model-fine-tuning)
- [Dual Generation Backend](#-dual-generation-backend)
- [Medical Safety Guardrails](#-medical-safety-guardrails)
- [Performance & Evaluation](#-performance--evaluation)
- [Roadmap](#-roadmap)
- [Author](#-author)

---

## 🔭 Overview

The **Agentic RAG Medical Assistant** is an end-to-end, production-ready AI system that answers medical queries using a **custom fine-tuned LLaMA 3.1 8B** model, backed by a **Corrective-RAG (CRAG)** pipeline orchestrated via **LangGraph**. It goes far beyond a simple chatbot:

- Every query is **classified, routed, and graded** before a single generation token is produced.
- Retrieved documents are **relevance-scored** using a secondary fast LLM (Gemma2-9b on Groq), with automatic query rewriting if no relevant context is found.
- A **dual-layer medical safety system** (regex PII detection + LLM-based output audit) intercepts unsafe or personally-identifiable content before it reaches the user.
- Conversation history is **persisted in Redis**, enabling true multi-turn sessions that survive server restarts and horizontal scaling.
- The system is **fully async** — no event loop blocking anywhere in the LangGraph pipeline.

> **Disclaimer:** This system is for informational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🧠 **Domain Fine-Tuning** | LLaMA 3.1 8B trained on 89,732 medical QA conversations via QLoRA (Unsloth, 4-bit) |
| 🔁 **Corrective-RAG (CRAG)** | Topic routing → ChromaDB retrieval → document grading → query rewriting (capped) → generation |
| ⚡ **Dual-LLM Architecture** | Groq LPU (Gemma2-9b) for sub-200ms routing; Ollama (LLaMA 3.1) for high-quality generation |
| 🔒 **Input PII Guard** | 6 regex pattern classes (SSN, email, phone, credit card, patient ID, NI number) — blocks before LLM |
| 🛡️ **Output Safety Audit** | LLM classifier intercepts definitive diagnoses, drug prescriptions, harmful advice |
| 💬 **Redis Session History** | Per-UUID session memory with configurable TTL; survives restarts and scales horizontally |
| ♻️ **Loop Guardrail** | `max_rewrite_loops` counter + LangGraph `recursion_limit` prevent infinite retrieval cycles |
| 🌐 **Switchable Backend** | Toggle between local Ollama and Hugging Face hosted inference via a single env var |
| 📊 **Structured Logging** | `structlog` with JSON (production) or colorized console (dev); every request carries a `request_id` |
| 🩺 **Health Check** | `/health` endpoint for Kubernetes liveness probes |
| 📖 **API Documentation** | Auto-generated OpenAPI docs at `/docs` (disabled in production) |

---

## 🏗️ System Architecture

### High-Level Flow

```
User Browser  ──POST /chat──►  FastAPI  ──►  LangGraph Pipeline
                                   │
              ◄──JSON answer────────┤
                                   │
                         ┌─────────▼──────────┐
                         │   topic_decision   │  ◄── Groq / Gemma2-9b
                         └────────┬───────────┘
                     on_topic ◄───┘───► off_topic
                         │                   │
              ┌──────────▼──────┐    ┌───────▼──────┐
              │  retrieve_docs  │    │  web_search  │ ◄── Wikipedia API
              │  (ChromaDB k=5) │    └──────────────┘
              └──────────┬──────┘
                         │
              ┌──────────▼──────────┐
              │  document_grader    │  ◄── Groq / Gemma2-9b (concurrent)
              └──────────┬──────────┘
               relevant ◄┘──► irrelevant
                   │                  │
       ┌───────────▼───────┐  ┌───────▼──────────┐
       │  generate_answer  │  │  rewrite_query   │ ◄── Groq (max 3x)
       │  (LLaMA 3.1 8B)   │  └──────┬───────────┘
       └───────────────────┘         └──► retrieve_docs (loop)
                   │
       ┌───────────▼─────────────────┐
       │  MedicalGuardrails (output) │  ◄── Groq safety audit
       └─────────────────────────────┘
                   │
              ◄────┘  safe response delivered
```

### LangGraph State Machine

Each request flows through a typed `AgentState` TypedDict:

```
question → on_topic → documents → grades → llm_output
session_id (per-UUID, Redis-backed)
rewrite_count (loop guard, max=3)
```

### Session Architecture

```
FastAPI worker 1 ──► Redis ◄── FastAPI worker 2
                      │
                 per-session chat history
                 (TTL: 1h, UUID-keyed)
```

---

## 🛠️ Tech Stack

### Core Backend
| Component | Technology | Role |
|---|---|---|
| Web Framework | FastAPI + Uvicorn | Async API server |
| Orchestration | LangGraph | Agentic state machine |
| LLM Chaining | LangChain | RAG chains, history management |
| Config | Pydantic Settings v2 | Typed, validated env config |
| Logging | structlog | Structured JSON / colorized logs |

### LLM Layer
| Component | Technology | Role |
|---|---|---|
| Generation | LLaMA 3.1 8B (fine-tuned) via Ollama | Final medical answer generation |
| Routing/Grading | Gemma2-9b via Groq LPU | Sub-200ms topic classification, doc grading, query rewriting |
| Embeddings | `all-MiniLM-L6-v2` (HuggingFace) | Semantic document search (384-dim) |

### Data & Storage
| Component | Technology | Role |
|---|---|---|
| Vector Store | ChromaDB (local) | Dense similarity retrieval |
| Session Store | Redis | Persistent per-session chat history |
| Document Loader | PyPDF + DirectoryLoader | Medical PDF ingestion |

### MLOps & Training
| Component | Technology | Role |
|---|---|---|
| Fine-Tuning | Unsloth + PEFT (LoRA, r=16) | QLoRA training on T4/A100 |
| Training Framework | TRL SFTTrainer | Supervised fine-tuning |
| Quantization | GGUF Q4_K_M | 4-bit local inference |
| Evaluation | HuggingFace `evaluate` | ROUGE, BLEU, METEOR |
| Retry Logic | Tenacity | Exponential backoff for LLM API calls |

### Frontend
| Component | Technology |
|---|---|
| UI | Bootstrap 5.3 + Vanilla JS |
| Template Engine | Jinja2 |

---

## 📁 Project Structure

```
Agentic-RAG-Medical-Assistant/
│
├── app.py                    # FastAPI application factory + routes + middleware
│
├── core/
│   ├── config.py             # Pydantic BaseSettings — all env vars validated here
│   └── logging.py            # structlog pipeline (JSON prod / colorized dev)
│
├── models/
│   └── schemas.py            # ChatRequest, ChatResponse, HealthResponse schemas
│
├── RAG/
│   ├── agent.py              # LangGraph AgentState TypedDict + structured output schemas
│   ├── rag.py                # RAGChatbot — full CRAG pipeline + LangGraph nodes
│   └── guardrails.py         # Dual-layer safety: PII input guard + LLM output audit
│
├── templates/
│   └── index.html            # Dark-mode ChatGPT-style frontend (Bootstrap 5.3)
│
├── Fine-Tuning/
│   ├── dataset_prep.ipynb    # Medical QA dataset formatting + HuggingFace push
│   ├── Fine_tuning.ipynb     # QLoRA fine-tuning (Unsloth + LLaMA 3.1 8B)
│   └── evaluation.ipynb      # ROUGE / BLEU / METEOR evaluation
│
├── .env.example              # All environment variable templates with comments
├── .gitignore                # Excludes .env, .venv, __pycache__, RAG/chroma, etc.
└── requirements.txt          # Pinned runtime dependencies
```

---

## 🚀 Quick Start

### Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.11+ | Use `python3 --version` to verify |
| Redis | `sudo apt install redis-server` or Docker |
| Ollama | `sudo snap install ollama` or [ollama.com](https://ollama.com) |
| Groq API key | Free at [console.groq.com](https://console.groq.com) |

### 1 — Clone & Create Virtual Environment

```bash
git clone https://github.com/RohanPatil2/Agentic-Medical-Assistant.git
cd Agentic-Medical-Assistant
python3 -m venv .venv
source .venv/bin/activate
```

### 2 — Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3 — Configure Environment

```bash
cp .env.example .env
```

Open `.env` and set at minimum:

```env
GROQ_API_KEY=gsk_your_groq_key_here
```

All other settings have sensible defaults. See the [Configuration Reference](#-configuration-reference) for full details.

### 4 — Start Redis

```bash
sudo systemctl start redis-server
redis-cli ping   # should return: PONG
```

### 5 — Pull the LLM via Ollama

```bash
# Confirm Ollama is running
curl http://localhost:11434/api/version

# Pull the fine-tuned medical model
HF_TOKEN=your_hf_token_here ollama pull huggingface.co/Rohanpatil02/llama3-ChatDoc
```

### 6 — Populate ChromaDB (one-time, only on first run)

```bash
python3 -c "
from core.config import get_settings
from RAG.rag import RAGChatbot
RAGChatbot(get_settings()).populate_chroma()
"
```

> Put your PDF medical documents in `RAG/data/` before running this command.

### 7 — Start the Server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open in browser:

```
http://localhost:8000/
```

---

## ⚙️ Configuration Reference

All settings are loaded from `.env` via Pydantic `BaseSettings`. Copy `.env.example` to `.env` and fill in your values.

| Variable | Default | Required | Description |
|---|---|---|---|
| `GROQ_API_KEY` | — | ✅ | Groq Cloud API key (get one free at console.groq.com) |
| `GENERATION_BACKEND` | `ollama` | | `ollama` or `huggingface` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | | Ollama server URL |
| `OLLAMA_MODEL` | `hf.co/Rohanpatil02/llama3-ChatDoc` | | Model served by Ollama |
| `GROQ_MODEL` | `gemma2-9b-it` | | Groq model for routing/grading |
| `HF_GENERATION_REPO_ID` | — | If HF backend | HuggingFace Transformers model repo id |
| `HF_HUB_API_TOKEN` | — | If HF backend | HuggingFace API token |
| `HF_MAX_NEW_TOKENS` | `512` | | Max tokens for HF generation |
| `HF_TEMPERATURE` | `0.1` | | Temperature for HF generation |
| `REDIS_URL` | `redis://localhost:6379/0` | | Redis connection URL |
| `SESSION_TTL_SECONDS` | `3600` | | Chat session TTL (seconds) |
| `CHROMA_PERSIST_DIR` | `RAG/chroma` | | ChromaDB persistence path |
| `RETRIEVER_TOP_K` | `5` | | Document chunks retrieved per query |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | | Embedding model identifier |
| `MAX_REWRITE_LOOPS` | `3` | | Max query-rewrite iterations (loop guard) |
| `LANGGRAPH_RECURSION_LIMIT` | `25` | | LangGraph secondary recursion cap |
| `LOG_LEVEL` | `INFO` | | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `ENVIRONMENT` | `development` | | `development` / `staging` / `production` (hides `/docs` in prod) |

---

## 📡 API Reference

Base URL: `http://localhost:8000`

### `POST /chat`

Submit a medical query to the agentic RAG pipeline.

**Request**
```json
{
  "user_query": "What are the early symptoms of type 2 diabetes?",
  "session_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `user_query` | string | ✅ | Medical question (max 2000 chars) |
| `session_id` | string (UUID) | | Omit to start a new session; include to continue an existing conversation |

**Response `200 OK`**
```json
{
  "answer": "Early symptoms of type 2 diabetes include increased thirst...",
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "request_id": "7f8e9a1b-3c4d-5e6f-7a8b-9c0d1e2f3a4b"
}
```

| Field | Description |
|---|---|
| `answer` | The guardrail-approved assistant response |
| `session_id` | Echo the same UUID in your next request to continue the conversation |
| `request_id` | Unique ID for this request — use it to correlate logs |

**Error Responses**

| Status | Reason |
|---|---|
| `422` | Query contains PII (email, phone, SSN, etc.) or is malformed |
| `500` | Internal pipeline error (check server logs for `request_id`) |

---

### `GET /health`

Liveness probe for Kubernetes / Docker health checks.

**Response `200 OK`**
```json
{
  "status": "healthy",
  "version": "2.0.0",
  "environment": "development"
}
```

---

### `GET /`

Serves the interactive chat UI (Bootstrap 5.3 dark-mode frontend).

---

## 🧬 Model Fine-Tuning

The generation model is a **QLoRA fine-tune of LLaMA 3.1 8B Instruct** trained on medical QA conversations.

### Dataset

| Property | Value |
|---|---|
| Source | `lavita/medical-qa-datasets` → `chatdoctor_healthcaremagic` |
| Size | 112,165 patient–doctor conversations |
| Train split | 89,732 examples (80%) |
| Test split | 22,433 examples (20%) |
| Format | LLaMA 3 instruct template (`<\|start_header_id\|>...<\|eot_id\|>`) |
| HuggingFace Hub | `sRohanpatil02/llama3-medical-dataset` |

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Base model | `unsloth/llama-3-8b-Instruct-bnb-4bit` |
| Method | QLoRA (4-bit base + LoRA adapters) |
| LoRA rank `r` | 16 |
| LoRA alpha | 16 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Max seq length | 2048 |
| Training steps | 100 (initial; increase for better results) |
| Learning rate | 2e-4 |
| Optimizer | `adamw_8bit` |
| Precision | `bf16` (if supported), else `fp16` |
| Hardware | Google Colab T4 GPU |

### Export & Serving

After training, the model is exported to GGUF Q4_K_M format and uploaded to HuggingFace Hub, then served locally via Ollama:

```bash
ollama pull huggingface.co/Rohanpatil02/llama3-ChatDoc
```

### Evaluation Results

| Metric | Score |
|---|---|
| ROUGE-1 | **0.29** |
| ROUGE-2 | 0.11 |
| BLEU | 0.08 |
| METEOR | 0.22 |

> ROUGE-1 of 0.29 is a strong result for a 4-bit compressed, 8B parameter model trained with only 100 steps.

---

## 🔀 Dual Generation Backend

The `GENERATION_BACKEND` environment variable lets you switch the generation LLM without any code changes:

### Option A: Local Ollama (default)
Runs the fine-tuned GGUF model on your own hardware. Best for data privacy and offline use.

```env
GENERATION_BACKEND=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=huggingface.co/Rohanpatil02/llama3-ChatDoc
```

### Option B: Hosted Hugging Face Inference
Routes generation to the HuggingFace Inference API. Requires a Transformers-format model (not GGUF-only). Best for zero-hardware deployment.

```env
GENERATION_BACKEND=huggingface
HF_GENERATION_REPO_ID=your-hf-org/your-transformers-model
HF_HUB_API_TOKEN=hf_your_token_here
HF_MAX_NEW_TOKENS=512
HF_TEMPERATURE=0.1
```

> Note: Routing, grading, and safety decisions always use Groq regardless of the generation backend setting.

---

## 🛡️ Medical Safety Guardrails

A dual-layer safety system is applied to every request.

### Layer 1 — Input PII Guard (sync, zero latency)

Six compiled regex patterns block any query containing:

| PII Type | Example |
|---|---|
| Email address | `user@example.com` |
| US Social Security Number | `123-45-6789` |
| Phone number | `+1 (555) 867-5309` |
| Credit card number | `4111 1111 1111 1111` |
| Patient ID label | `Patient ID: 99123` |
| National Insurance number (UK) | `QQ 12 34 56 A` |

If PII is detected → `422 Unprocessable Entity` returned immediately, no LLM call made.

### Layer 2 — Output Safety Audit (async, Groq LLM)

After the RAG pipeline generates an answer, a Groq/Gemma2-9b classifier audits it for:

- ❌ Definitive diagnosis (`"You have diabetes"`)
- ❌ Specific prescription or dosage recommendations
- ❌ Advice to stop existing medical treatment
- ❌ Potentially harmful medical guidance

If flagged → safe fallback response is returned:
> *"I can provide general medical information, but I'm not able to offer a definitive diagnosis or personalised medical advice for your situation. Please consult a qualified healthcare professional..."*

---

## 📈 Performance & Evaluation

| Metric | Value |
|---|---|
| ROUGE-1 | 0.29 |
| Groq routing latency | ~150–200ms |
| ChromaDB retrieval (top-5) | ~20–50ms |
| Full pipeline (cold) | ~3–8s |
| Full pipeline (warm) | ~2–5s |
| Session history backend | Redis (persistent, scalable) |
| Max concurrent sessions | Unlimited (Redis-backed) |

---

## 🔮 Roadmap

- [ ] **HIPAA-Compliant Data Handling** — Enhanced PII detection + audit logging
- [ ] **Confidence Scoring** — Uncertainty estimation per answer
- [ ] **Multilingual Support** — Query routing for non-English medical questions
- [ ] **Docker Compose** — One-command deployment of FastAPI + Redis + ChromaDB
- [ ] **Prometheus Metrics** — Request throughput, pipeline latency, error rates
- [ ] **LoRA Adapter Hot-Swap** — Switch domain adapters at runtime without restart
- [ ] **Long-Term Memory** — Cross-session persistent patient context (opt-in)
- [ ] **Fine-Tune v2** — LLaMA 3.2 3B with 1200+ training steps and packing enabled

---

## 👤 Author

<div align="center">

**Rohan Upendra Patil**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-RohanPatil2-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/RohanPatil2)
[![GitHub](https://img.shields.io/badge/GitHub-RohanPatil2-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/RohanPatil2)
[![Email](https://img.shields.io/badge/Email-rohantechdev%40gmail.com-EA4335?style=for-the-badge&logo=gmail&logoColor=white)](mailto:rohantechdev@gmail.com)

</div>

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

*Built with precision, designed for reliability, guarded for safety.*

</div>
