# FicusML — Project Design & Architecture

## 1. Project Overview

FicusML is a full-stack ML project built for the Ficus internship selection hackathon. The goal is to take a raw business dataset from end-to-end: train a machine learning model, expose it as a REST API, wrap it in the Model Context Protocol (MCP), and connect it to a Large Language Model so the LLM can call the ML model as a tool during a real conversation.

**Chosen problem:** Option A — Payment Delay Risk Classification in Telecom  
**Dataset:** `data/raw/telecomunicatii.csv`  
**Target variable:** `payment_delay` (binary: `yes` / `no`)  
**Business goal:** Identify telecom customers at risk of late payment so the company can intervene proactively.

---

## 2. High-Level Architecture

```
telecomunicatii.csv
        │
        ▼
  ┌─────────────┐
  │  train.py   │  ── trains sklearn classifier ──► models/model.pkl
  └─────────────┘

                    ┌──────────────────────────────────────┐
                    │     FastAPI + FastMCP Server          │
                    │  (single uvicorn process)             │
                    │                                       │
                    │  POST /predict  ◄── REST clients      │
                    │  GET  /mcp/sse  ◄── MCP SSE clients   │
                    │                                       │
                    │  loads models/model.pkl at startup    │
                    └──────────────┬───────────────────────┘
                                   │ SSE connection
                                   ▼
                    ┌──────────────────────────────────────┐
                    │        bedrock_demo.py               │
                    │  (standalone agentic loop script)    │
                    │                                       │
                    │  1. Connect to FastMCP via SSE        │
                    │  2. Discover tools from MCP server    │
                    │  3. Send query + tool schemas         │
                    │     to AWS Bedrock (Claude)           │
                    │  4. Receive toolUse block             │
                    │  5. Call MCP tool with args           │
                    │  6. Feed toolResult back to Bedrock   │
                    │  7. Print final LLM answer            │
                    └──────────────────────────────────────┘

                    ┌──────────────────────────────────────┐
                    │         Docker Compose               │
                    │                                       │
                    │  [ficusml]  FastAPI + FastMCP server  │
                    │  [openwebui] OpenWebUI frontend       │
                    │    └── connected to FastMCP server    │
                    └──────────────────────────────────────┘
```

---

## 3. Component Breakdown

### 3.1 ML Pipeline

**Files:** `src/ficusml/ml/train.py`, `src/ficusml/ml/preprocessing.py`, `src/ficusml/ml/predict.py`

The ML pipeline is a standard sklearn workflow:

- **preprocessing.py** — encodes categorical features (`state`, `area_code`, `international_plan`, `voice_mail_plan`), scales numeric features, returns a fitted `ColumnTransformer`
- **train.py** — loads `telecomunicatii.csv`, applies preprocessing, trains a `RandomForestClassifier`, evaluates on a hold-out split, saves the pipeline to `models/model.pkl`
- **predict.py** — loads `models/model.pkl` at import time, exposes a `predict(features: dict) -> dict` function that returns `{"payment_delay": "yes"|"no", "probability": float}`

The sklearn `Pipeline` object bundles preprocessor + classifier so that `predict.py` only needs to call `pipeline.predict()` without re-applying preprocessing manually.

### 3.2 FastAPI REST Server

**File:** `src/ficusml/api/main.py`, `src/ficusml/api/schemas.py`

A FastAPI application with one mandatory endpoint:

```
POST /predict
Body: JSON with all feature columns (see schemas.py for Pydantic model)
Response: {"payment_delay": "yes"|"no", "probability": float}
```

The server loads the model on startup via a FastAPI lifespan event. `schemas.py` defines the `CustomerFeatures` Pydantic model with all input fields from the dataset.

### 3.3 FastMCP Server

**File:** `src/ficusml/mcp/server.py`

FastMCP is mounted on top of the FastAPI app, adding MCP protocol support at `/mcp`. This means one `uvicorn` process serves both REST and MCP.

The MCP server exposes one tool:

```
Tool: predict_payment_delay
Input: same fields as POST /predict
Output: {"payment_delay": "yes"|"no", "probability": float}
```

Optionally, it exposes:
- A **resource** (`dataset://stats`) returning summary statistics about the training data
- A **prompt template** for LLMs to interpret the prediction result in business language

### 3.4 Bedrock Demo Script (Agentic Loop)

**File:** `scripts/bedrock_demo.py`

A standalone Python script that demonstrates Part 4 of the hackathon: an LLM autonomously calling the ML tool to answer a business question.

**Step-by-step flow:**

1. Connect to the running FastMCP server over SSE using the `mcp` Python SDK
2. Call `session.list_tools()` to discover available tools and their schemas
3. Convert MCP tool schemas to Bedrock's `toolConfig` format
4. Send a hardcoded user query to AWS Bedrock's `converse` API:
   > "Avem un client cu contul deschis de 120 de luni, plan internațional activ, 3 apeluri la relații clienți... are risc de întârziere la plată?"
5. Receive a response with `stopReason = "tool_use"` and a `toolUse` block
6. Extract tool name + arguments from the `toolUse` block
7. Call `session.call_tool(name, arguments)` on the MCP server
8. Append the `toolResult` to the conversation and call Bedrock again
9. Print the final answer (Bedrock interprets the prediction in business context)

**AWS credentials** are loaded from environment variables:
```
AWS_ACCESS_KEY_ID
AWS_SECRET_ACCESS_KEY
AWS_DEFAULT_REGION
```

Default model: `anthropic.claude-3-5-sonnet-20241022-v2:0` (configurable via `BEDROCK_MODEL_ID` env var).

### 3.5 Docker Compose

**File:** `docker-compose.yaml`

Two services:

| Service | Image | Port | Purpose |
|---------|-------|------|---------|
| `ficusml` | built from `docker/Dockerfile` | 8000 | FastAPI + FastMCP server |
| `openwebui` | `ghcr.io/open-webui/open-webui:main` | 3000 | Web UI for interacting with the MCP server |

OpenWebUI is configured via environment variables to use the FastMCP server as its MCP backend, allowing browser-based demos of the full agentic loop.

---

## 4. Dataset & Features

**File:** `data/raw/telecomunicatii.csv`  
**Target:** `payment_delay` (yes / no)

| Feature | Type | Description |
|---------|------|-------------|
| `state` | categorical | US state of the customer |
| `area_code` | categorical | Phone area code |
| `account_length` | numeric | How long the account has been active (months) |
| `international_plan` | binary (yes/no) | Has international calling plan |
| `voice_mail_plan` | binary (yes/no) | Has voicemail plan |
| `number_vmail_messages` | numeric | Number of voicemail messages |
| `total_day_minutes` | numeric | Total daytime call minutes |
| `total_day_calls` | numeric | Total daytime call count |
| `total_day_charge` | numeric | Total daytime charges |
| `total_eve_minutes` | numeric | Total evening call minutes |
| `total_eve_calls` | numeric | Total evening call count |
| `total_eve_charge` | numeric | Total evening charges |
| `total_night_minutes` | numeric | Total nighttime call minutes |
| `total_night_calls` | numeric | Total nighttime call count |
| `total_night_charge` | numeric | Total nighttime charges |
| `total_intl_minutes` | numeric | Total international call minutes |
| `total_intl_calls` | numeric | Total international call count |
| `total_intl_charge` | numeric | Total international charges |
| `number_customer_service_calls` | numeric | Calls to customer service |

---

## 5. Tech Stack

| Layer | Technology |
|-------|-----------|
| ML | `scikit-learn` (RandomForestClassifier + Pipeline) |
| REST API | `fastapi`, `uvicorn` |
| MCP server | `fastmcp` |
| MCP client | `mcp` Python SDK |
| LLM integration | `boto3` → AWS Bedrock (Claude 3.5 Sonnet) |
| Data | `pandas`, `numpy` |
| Containerisation | Docker, Docker Compose |
| UI | OpenWebUI |

---

## 6. Project File Structure

```
FicusML/
├── data/
│   ├── raw/
│   │   └── telecomunicatii.csv        # source dataset
│   └── processed/                     # intermediate artifacts
├── models/
│   └── model.pkl                      # trained sklearn pipeline (generated)
├── notebooks/                         # exploratory analysis
├── scripts/
│   └── bedrock_demo.py                # standalone Bedrock agentic loop demo
├── src/
│   └── ficusml/
│       ├── config.py                  # env vars, file paths
│       ├── ml/
│       │   ├── preprocessing.py       # feature encoding & scaling
│       │   ├── train.py               # model training script
│       │   └── predict.py             # inference wrapper
│       ├── api/
│       │   ├── main.py                # FastAPI app + lifespan
│       │   └── schemas.py             # Pydantic request/response models
│       └── mcp/
│           └── server.py              # FastMCP tools, resources, prompts
├── docker/
│   └── Dockerfile
├── docker-compose.yaml
├── requirements.txt
├── docs/
│   └── DESIGN.md                      # this file
└── .env.example                       # required environment variables
```

---

## 7. Environment Variables

```bash
# AWS Bedrock (required for bedrock_demo.py)
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=us-east-1
BEDROCK_MODEL_ID=anthropic.claude-3-5-sonnet-20241022-v2:0

# App
MODEL_PATH=models/model.pkl
MCP_SERVER_URL=http://localhost:8000/mcp
```
