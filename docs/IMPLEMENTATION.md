# FicusML — Implementation Guide

> Covers everything except model training. For ML training details see `docs/DESIGN.md`.  
> Python 3.14.2 · FastAPI + FastMCP on port 8000 · SSE transport · Docker Compose with OpenWebUI

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Project Setup](#2-project-setup)
3. [Dependencies — requirements.txt](#3-dependencies--requirementstxt)
4. [Environment Variables — .env.example](#4-environment-variables--envexample)
5. [Centralised Config — config.py](#5-centralised-config--configpy)
6. [API Schemas — api/schemas.py](#6-api-schemas--apischemaspy)
7. [ML Inference Wrapper — ml/predict.py](#7-ml-inference-wrapper--mlpredictpy)
8. [FastAPI Application — api/main.py](#8-fastapi-application--apimainpy)
9. [FastMCP Server — mcp/server.py](#9-fastmcp-server--mcpserverpy)
10. [Bedrock Demo Script — scripts/bedrock_demo.py](#10-bedrock-demo-script--scriptsbedrock_demopy)
11. [Dockerfile — docker/Dockerfile](#11-dockerfile--dockerdockerfile)
12. [Docker Compose — docker-compose.yaml](#12-docker-compose--docker-composeyaml)
13. [Running Locally (no Docker)](#13-running-locally-no-docker)
14. [Running with Docker Compose](#14-running-with-docker-compose)
15. [Verifying Each Layer](#15-verifying-each-layer)

---

## 1. Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.14.2 | Must match Dockerfile base image |
| pip | latest | `pip install --upgrade pip` |
| Docker Desktop | 24+ | For Docker Compose setup |
| AWS account | — | Bedrock access enabled in your region |
| Bedrock model access | — | Enable `claude-3-5-sonnet-20241022-v2:0` in the AWS Bedrock console |
| Trained model | — | `models/model.pkl` must exist before starting the server (run `train.py` first) |

---

## 2. Project Setup

```bash
# Clone / enter the project
cd FicusML

# Create a virtual environment
python3.14 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy env file and fill in your values
cp .env.example .env
```

Directory structure you will build:

```
FicusML/
├── data/raw/telecomunicatii.csv
├── models/                        # model.pkl lands here after training
├── scripts/
│   └── bedrock_demo.py
├── src/ficusml/
│   ├── __init__.py
│   ├── config.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── schemas.py
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── preprocessing.py
│   │   ├── train.py
│   │   └── predict.py
│   └── mcp/
│       ├── __init__.py
│       └── server.py
├── docker/Dockerfile
├── docker-compose.yaml
├── requirements.txt
├── .env.example
└── docs/
    ├── DESIGN.md
    └── IMPLEMENTATION.md
```

---

## 3. Dependencies — `requirements.txt`

```text
# Web framework
fastapi==0.115.5
uvicorn[standard]==0.32.0

# MCP
fastmcp==2.3.3
mcp==1.8.0

# ML
scikit-learn==1.5.2
pandas==2.2.3
numpy==2.1.3
joblib==1.4.2

# AWS
boto3==1.35.76

# Validation
pydantic==2.9.2
pydantic-settings==2.6.1

# Utilities
python-dotenv==1.0.1
httpx==0.27.2          # used by mcp SSE client internally
anyio==4.6.2
```

> **Note on Python 3.14:** Some packages may ship wheels only up to 3.12/3.13. If a wheel is unavailable, pip will attempt to build from source — ensure you have a C compiler (`xcode-select --install` on macOS, `build-essential` on Ubuntu).

---

## 4. Environment Variables — `.env.example`

```bash
# ── AWS Bedrock ────────────────────────────────────────────────────────────
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_DEFAULT_REGION=us-east-1

# Model ID — must be enabled in your Bedrock console for this region
BEDROCK_MODEL_ID=anthropic.claude-3-5-sonnet-20241022-v2:0

# ── Application ────────────────────────────────────────────────────────────
MODEL_PATH=models/model.pkl

# URL the demo script uses to connect to FastMCP over SSE
# In Docker: use the service name, e.g. http://ficusml:8000/mcp/sse
# Locally:   http://localhost:8000/mcp/sse
MCP_SSE_URL=http://localhost:8000/mcp/sse
```

Copy this to `.env` and fill in real values. `.env` is already in `.gitignore` — never commit it.

---

## 5. Centralised Config — `src/ficusml/config.py`

All environment variable access goes through this one module. Every other module imports from here — no `os.getenv` calls scattered across the codebase.

```python
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # AWS
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_default_region: str = "us-east-1"
    bedrock_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"

    # App
    model_path: Path = Path("models/model.pkl")
    mcp_sse_url: str = "http://localhost:8000/mcp/sse"


settings = Settings()
```

**Usage in other modules:**
```python
from ficusml.config import settings

model_path = settings.model_path
region = settings.aws_default_region
```

---

## 6. API Schemas — `src/ficusml/api/schemas.py`

Pydantic v2 models for request validation and response serialisation. Field names match the CSV column names exactly so there is no mapping layer needed.

```python
from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Input features for the payment delay classifier."""

    state: str = Field(..., examples=["OH"])
    area_code: str = Field(..., examples=["area_code_415"])
    account_length: int = Field(..., ge=0, examples=[120])
    international_plan: str = Field(..., pattern="^(yes|no)$", examples=["no"])
    voice_mail_plan: str = Field(..., pattern="^(yes|no)$", examples=["yes"])
    number_vmail_messages: int = Field(..., ge=0, examples=[25])
    total_day_minutes: float = Field(..., ge=0, examples=[265.1])
    total_day_calls: int = Field(..., ge=0, examples=[110])
    total_day_charge: float = Field(..., ge=0, examples=[45.07])
    total_eve_minutes: float = Field(..., ge=0, examples=[197.4])
    total_eve_calls: int = Field(..., ge=0, examples=[99])
    total_eve_charge: float = Field(..., ge=0, examples=[16.78])
    total_night_minutes: float = Field(..., ge=0, examples=[244.7])
    total_night_calls: int = Field(..., ge=0, examples=[91])
    total_night_charge: float = Field(..., ge=0, examples=[11.01])
    total_intl_minutes: float = Field(..., ge=0, examples=[10.0])
    total_intl_calls: int = Field(..., ge=0, examples=[3])
    total_intl_charge: float = Field(..., ge=0, examples=[2.70])
    number_customer_service_calls: int = Field(..., ge=0, examples=[1])


class PredictionResponse(BaseModel):
    """Classifier output."""

    payment_delay: str = Field(..., examples=["yes"])
    probability: float = Field(..., ge=0.0, le=1.0, examples=[0.73])
```

---

## 7. ML Inference Wrapper — `src/ficusml/ml/predict.py`

Loads `model.pkl` once at module import time. Exposes a single `predict()` function used by both the FastAPI endpoint and the MCP tool — the two consumers never call `joblib.load` themselves.

```python
import joblib
import pandas as pd

from ficusml.config import settings

_pipeline = None


def _load_pipeline():
    global _pipeline
    if _pipeline is None:
        if not settings.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {settings.model_path}. "
                "Run ml/train.py first."
            )
        _pipeline = joblib.load(settings.model_path)
    return _pipeline


def predict(features: dict) -> dict:
    """
    Run the trained pipeline on a single customer record.

    Args:
        features: dict mapping column names to values (matches CustomerFeatures fields)

    Returns:
        {"payment_delay": "yes"|"no", "probability": float}
    """
    pipeline = _load_pipeline()
    df = pd.DataFrame([features])
    label = pipeline.predict(df)[0]
    proba = pipeline.predict_proba(df)[0]

    # predict_proba returns [prob_no, prob_yes] — label order depends on pipeline
    classes = list(pipeline.classes_)
    yes_index = classes.index("yes")
    probability = float(proba[yes_index])

    return {
        "payment_delay": str(label),
        "probability": probability,
    }
```

**Key design decisions:**
- Lazy loading with `_load_pipeline()` means the model is loaded on first call, not at import time. This makes unit testing easier (tests that don't call `predict()` don't need the model file).
- `pd.DataFrame([features])` wraps the dict in a single-row DataFrame — this is what the sklearn Pipeline expects.
- Class order from `pipeline.classes_` is used to find the `yes` probability safely, regardless of how the encoder ordered the labels.

---

## 8. FastAPI Application — `src/ficusml/api/main.py`

The FastAPI app is created here and the MCP server (from `mcp/server.py`) is mounted onto it. Everything runs in one uvicorn process.

```python
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ficusml.api.schemas import CustomerFeatures, PredictionResponse
from ficusml.ml.predict import predict, _load_pipeline
from ficusml.mcp.server import mcp


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Eagerly load the model at startup so the first request is not slow
    # and startup failure is caught early.
    _load_pipeline()
    yield


app = FastAPI(
    title="FicusML",
    description="Payment delay risk classifier — REST + MCP",
    version="1.0.0",
    lifespan=lifespan,
)

# Mount the FastMCP SSE app at /mcp
# SSE endpoint will be at  GET  /mcp/sse
# Message endpoint will be at  POST /mcp/messages/
app.mount("/mcp", mcp.sse_app())


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(body: CustomerFeatures) -> PredictionResponse:
    result = predict(body.model_dump())
    return PredictionResponse(**result)
```

**Endpoints summary:**

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/health` | Liveness check |
| `POST` | `/predict` | REST prediction endpoint |
| `GET` | `/mcp/sse` | MCP SSE connection (clients connect here) |
| `POST` | `/mcp/messages/` | MCP message channel |
| `GET` | `/docs` | Auto-generated Swagger UI |

**Running the server:**
```bash
uvicorn ficusml.api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 9. FastMCP Server — `src/ficusml/mcp/server.py`

The `FastMCP` instance is created here and imported by `api/main.py` for mounting. This file defines all MCP tools, resources, and prompt templates.

```python
import pandas as pd
from fastmcp import FastMCP

from ficusml.ml.predict import predict
from ficusml.config import settings

mcp = FastMCP(
    name="FicusML",
    instructions=(
        "You have access to a payment delay risk classifier trained on telecom customer data. "
        "Use the predict_payment_delay tool to assess whether a specific customer is at risk. "
        "Always interpret the probability alongside the label — a probability above 0.7 is high risk."
    ),
)


# ── Tool ──────────────────────────────────────────────────────────────────────

@mcp.tool()
def predict_payment_delay(
    state: str,
    area_code: str,
    account_length: int,
    international_plan: str,
    voice_mail_plan: str,
    number_vmail_messages: int,
    total_day_minutes: float,
    total_day_calls: int,
    total_day_charge: float,
    total_eve_minutes: float,
    total_eve_calls: int,
    total_eve_charge: float,
    total_night_minutes: float,
    total_night_calls: int,
    total_night_charge: float,
    total_intl_minutes: float,
    total_intl_calls: int,
    total_intl_charge: float,
    number_customer_service_calls: int,
) -> dict:
    """
    Predict whether a telecom customer is at risk of a payment delay.

    Returns a JSON object with:
    - payment_delay: "yes" or "no"
    - probability: float between 0 and 1 (probability of delay)
    """
    features = {
        "state": state,
        "area_code": area_code,
        "account_length": account_length,
        "international_plan": international_plan,
        "voice_mail_plan": voice_mail_plan,
        "number_vmail_messages": number_vmail_messages,
        "total_day_minutes": total_day_minutes,
        "total_day_calls": total_day_calls,
        "total_day_charge": total_day_charge,
        "total_eve_minutes": total_eve_minutes,
        "total_eve_calls": total_eve_calls,
        "total_eve_charge": total_eve_charge,
        "total_night_minutes": total_night_minutes,
        "total_night_calls": total_night_calls,
        "total_night_charge": total_night_charge,
        "total_intl_minutes": total_intl_minutes,
        "total_intl_calls": total_intl_calls,
        "total_intl_charge": total_intl_charge,
        "number_customer_service_calls": number_customer_service_calls,
    }
    return predict(features)


# ── Resource ──────────────────────────────────────────────────────────────────

@mcp.resource("dataset://stats")
def dataset_stats() -> str:
    """Summary statistics for the training dataset."""
    try:
        df = pd.read_csv("data/raw/telecomunicatii.csv")
        total = len(df)
        delay_yes = int((df["payment_delay"] == "yes").sum())
        delay_no = total - delay_yes
        return (
            f"Training dataset: {total} records\n"
            f"  payment_delay = yes: {delay_yes} ({delay_yes/total:.1%})\n"
            f"  payment_delay = no:  {delay_no} ({delay_no/total:.1%})\n"
            f"  Features: {len(df.columns) - 1} input columns"
        )
    except FileNotFoundError:
        return "Dataset file not found."


# ── Prompt template ───────────────────────────────────────────────────────────

@mcp.prompt()
def interpret_prediction(payment_delay: str, probability: float) -> str:
    """Generate a business-language interpretation of a prediction result."""
    risk_level = (
        "ridicat" if probability > 0.7
        else "moderat" if probability > 0.4
        else "scăzut"
    )
    action = (
        "Contactați imediat echipa de relații clienți pentru a oferi un plan de plată flexibil."
        if payment_delay == "yes" and probability > 0.7
        else "Monitorizați contul în luna următoare."
        if payment_delay == "yes"
        else "Nu este necesară nicio acțiune imediată."
    )
    return (
        f"Rezultatul clasificatorului: întârziere la plată = {payment_delay.upper()} "
        f"(probabilitate {probability:.1%}, risc {risk_level}).\n"
        f"Recomandare: {action}"
    )
```

**What the MCP server exposes:**

| Type | Name | Description |
|------|------|-------------|
| Tool | `predict_payment_delay` | Runs the ML classifier, returns label + probability |
| Resource | `dataset://stats` | Dataset summary statistics |
| Prompt | `interpret_prediction` | Business-language interpretation template |

---

## 10. Bedrock Demo Script — `scripts/bedrock_demo.py`

A standalone async script. Run it while the FastMCP server is already running on port 8000.

```python
"""
Bedrock agentic demo — connects to the FicusML FastMCP server via SSE,
discovers the predict_payment_delay tool, then lets Claude (via AWS Bedrock)
decide when to call it to answer a business question.

Usage:
    python scripts/bedrock_demo.py

Requirements:
    - FastMCP server running at MCP_SSE_URL (default: http://localhost:8000/mcp/sse)
    - AWS credentials set in .env or environment
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import boto3
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.sse import sse_client

# Load .env from project root
load_dotenv(Path(__file__).parent.parent / ".env")

MCP_SSE_URL = os.getenv("MCP_SSE_URL", "http://localhost:8000/mcp/sse")
BEDROCK_MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20241022-v2:0"
)
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

# Hardcoded demo query in Romanian (mirrors the hackathon example)
DEMO_QUERY = (
    "Avem un client din statul OH, area_code_415, cont activ de 120 de luni, "
    "fără plan internațional, cu plan voicemail și 25 de mesaje vocale. "
    "A folosit 265.1 minute ziua (110 apeluri, cost 45.07$), "
    "197.4 minute seara (99 apeluri, cost 16.78$), "
    "244.7 minute noaptea (91 apeluri, cost 11.01$), "
    "10 minute internațional (3 apeluri, cost 2.70$), "
    "și a sunat la relații clienți de 3 ori. "
    "Folosește instrumentul de predicție și spune-mi dacă are risc de întârziere la plată "
    "și ce ar trebui să facem."
)


def mcp_tools_to_bedrock(mcp_tools: list) -> list:
    """Convert MCP tool schemas to Bedrock toolConfig format."""
    bedrock_tools = []
    for tool in mcp_tools:
        bedrock_tools.append({
            "toolSpec": {
                "name": tool.name,
                "description": tool.description or "",
                "inputSchema": {
                    "json": tool.inputSchema,
                },
            }
        })
    return bedrock_tools


async def run_agentic_loop(session: ClientSession) -> None:
    """Core agentic loop: Bedrock ↔ MCP tool calls."""
    bedrock = boto3.client("bedrock-runtime", region_name=AWS_REGION)

    # Discover tools from MCP server
    tools_result = await session.list_tools()
    bedrock_tools = mcp_tools_to_bedrock(tools_result.tools)

    print(f"Discovered {len(tools_result.tools)} MCP tool(s):")
    for t in tools_result.tools:
        print(f"  · {t.name}")
    print()
    print(f"Query: {DEMO_QUERY}\n")
    print("─" * 60)

    messages = [{"role": "user", "content": [{"text": DEMO_QUERY}]}]

    # Agentic loop — continues until Bedrock stops requesting tool calls
    while True:
        response = bedrock.converse(
            modelId=BEDROCK_MODEL_ID,
            messages=messages,
            toolConfig={"tools": bedrock_tools},
        )

        stop_reason = response["stopReason"]
        assistant_content = response["output"]["message"]["content"]

        # Add assistant turn to conversation history
        messages.append({
            "role": "assistant",
            "content": assistant_content,
        })

        if stop_reason == "end_turn":
            # Final answer — extract text and print
            for block in assistant_content:
                if "text" in block:
                    print("\nRăspuns Claude:")
                    print(block["text"])
            break

        if stop_reason == "tool_use":
            # One or more tool calls requested — route each to MCP
            tool_results = []

            for block in assistant_content:
                if "toolUse" not in block:
                    continue

                tool_use = block["toolUse"]
                tool_name = tool_use["name"]
                tool_input = tool_use["input"]
                tool_use_id = tool_use["toolUseId"]

                print(f"Bedrock calls tool: {tool_name}")
                print(f"  Arguments: {json.dumps(tool_input, indent=4)}")

                # Call the MCP tool
                mcp_result = await session.call_tool(tool_name, tool_input)

                # Extract the result content
                result_text = ""
                for content_block in mcp_result.content:
                    if hasattr(content_block, "text"):
                        result_text += content_block.text
                    elif hasattr(content_block, "model_dump"):
                        result_text += json.dumps(content_block.model_dump())

                print(f"  Result: {result_text}\n")

                tool_results.append({
                    "toolUseId": tool_use_id,
                    "content": [{"text": result_text}],
                })

            # Feed all tool results back to Bedrock as a user turn
            messages.append({
                "role": "user",
                "content": [{"toolResult": r} for r in tool_results],
            })

        else:
            print(f"Unexpected stop reason: {stop_reason}")
            break


async def main() -> None:
    print(f"Connecting to FastMCP server at {MCP_SSE_URL} ...")

    try:
        async with sse_client(MCP_SSE_URL) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                await run_agentic_loop(session)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
```

**What happens when you run it:**

```
Connecting to FastMCP server at http://localhost:8000/mcp/sse ...
Discovered 1 MCP tool(s):
  · predict_payment_delay

Query: Avem un client din statul OH ...
────────────────────────────────────────────────────────────
Bedrock calls tool: predict_payment_delay
  Arguments: {
      "state": "OH",
      "area_code": "area_code_415",
      ...
  }
  Result: {"payment_delay": "yes", "probability": 0.82}

Răspuns Claude:
Clientul prezintă un risc ridicat de întârziere la plată (probabilitate 82%).
Vă recomand să contactați echipa de relații clienți imediat...
```

---

## 11. Dockerfile — `docker/Dockerfile`

```dockerfile
FROM python:3.14-slim

WORKDIR /app

# Install system deps needed to compile packages without wheels for 3.14
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies before copying source
# (layer is cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY models/ ./models/
COPY data/ ./data/
COPY .env .env

# Install the package in editable mode so imports work
RUN pip install --no-cache-dir -e src/

EXPOSE 8000

CMD ["uvicorn", "ficusml.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

> **Important:** Build the Docker image *after* running `train.py` locally so `models/model.pkl` exists and is copied in. The container does not train the model — it only serves it.

---

## 12. Docker Compose — `docker-compose.yaml`

```yaml
services:

  ficusml:
    build:
      context: .
      dockerfile: docker/Dockerfile
    ports:
      - "8000:8000"
    env_file:
      - .env
    volumes:
      # Allow model updates without rebuilding the image
      - ./models:/app/models:ro
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 10s
      timeout: 5s
      retries: 5
      start_period: 15s

  openwebui:
    image: ghcr.io/open-webui/open-webui:main
    ports:
      - "3000:8080"
    environment:
      # Tell OpenWebUI which MCP server to connect to
      # ficusml is the service name — Docker resolves it on the internal network
      MCP_SERVER_URL: http://ficusml:8000/mcp/sse
      WEBUI_SECRET_KEY: change-me-in-production
    volumes:
      - openwebui_data:/app/backend/data
    depends_on:
      ficusml:
        condition: service_healthy

volumes:
  openwebui_data:
```

**Network:** Both services share Docker Compose's default bridge network. OpenWebUI reaches the FastMCP server at `http://ficusml:8000/mcp/sse` using the service name as hostname — this is why `MCP_SSE_URL` is different inside Docker vs. running locally.

---

## 13. Running Locally (no Docker)

**Step 1 — Train the model** (do this first, only once):
```bash
source .venv/bin/activate
python -m ficusml.ml.train
# Produces: models/model.pkl
```

**Step 2 — Start the server:**
```bash
uvicorn ficusml.api.main:app --host 0.0.0.0 --port 8000 --reload
```

**Step 3 — Verify the server:**
```bash
# Health check
curl http://localhost:8000/health

# REST prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "state": "OH",
    "area_code": "area_code_415",
    "account_length": 120,
    "international_plan": "no",
    "voice_mail_plan": "yes",
    "number_vmail_messages": 25,
    "total_day_minutes": 265.1,
    "total_day_calls": 110,
    "total_day_charge": 45.07,
    "total_eve_minutes": 197.4,
    "total_eve_calls": 99,
    "total_eve_charge": 16.78,
    "total_night_minutes": 244.7,
    "total_night_calls": 91,
    "total_night_charge": 11.01,
    "total_intl_minutes": 10.0,
    "total_intl_calls": 3,
    "total_intl_charge": 2.70,
    "number_customer_service_calls": 3
  }'
```

**Step 4 — Run the Bedrock demo:**
```bash
# In a second terminal (server must stay running)
source .venv/bin/activate
python scripts/bedrock_demo.py
```

---

## 14. Running with Docker Compose

```bash
# 1. Train the model locally first (Docker does not train)
python -m ficusml.ml.train

# 2. Build and start all services
docker compose up --build

# 3. Access points:
#    FastAPI docs:  http://localhost:8000/docs
#    FastMCP SSE:   http://localhost:8000/mcp/sse
#    OpenWebUI:     http://localhost:3000

# 4. Stop everything
docker compose down
```

**Connecting OpenWebUI to the MCP server:**  
In the OpenWebUI interface → Settings → Connections → MCP Servers → add `http://ficusml:8000/mcp/sse`. OpenWebUI will discover the `predict_payment_delay` tool automatically and the embedded LLM can call it during chat.

---

## 15. Verifying Each Layer

| Layer | How to verify |
|-------|--------------|
| **Model loaded** | Server logs show `Model loaded from models/model.pkl` at startup |
| **REST API** | `curl POST /predict` returns `{"payment_delay": "yes"\|"no", "probability": float}` |
| **MCP server** | `curl -N http://localhost:8000/mcp/sse` streams SSE events |
| **MCP tool discovery** | Bedrock demo prints `Discovered 1 MCP tool(s): · predict_payment_delay` |
| **Agentic loop** | Bedrock demo prints `Bedrock calls tool:` then Claude's final Romanian answer |
| **Docker health** | `docker compose ps` shows `ficusml` as `healthy` |
| **OpenWebUI** | Chat message `"Care este riscul clientului X?"` causes Claude to call the MCP tool |
