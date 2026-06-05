import pandas as pd
from fastapi import FastAPI, HTTPException

from ficusml.api.schemas import CustomerFeatures, PredictionResponse
from ficusml.ml.predict import RiskPredictor
from ficusml.mcp.server import mcp

app = FastAPI(
    title="FicusML",
    description="Telecom payment-delay risk classifier + MCP server",
    version="1.0.0",
)

# Cerinta 3: FastMCP montat pe FastAPI — http endpoint la /mcp/
app.mount("/mcp", mcp.http_app(transport="streamable-http"))

_predictor: RiskPredictor | None = None


def get_predictor() -> RiskPredictor:
    """Load the model on first use so the server can boot without it."""
    global _predictor
    if _predictor is None:
        try:
            _predictor = RiskPredictor()
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Model not available yet: {exc}",
            )
    return _predictor


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(body: CustomerFeatures) -> PredictionResponse:
    predictor = get_predictor()
    df = pd.DataFrame([body.model_dump()])
    result = predictor.predict(df)
    return PredictionResponse(**result)
