#!/usr/bin/env python3
"""Telecom Risk MCP Server - expune modelul ML ca Tool MCP."""

import json
import logging
import os
import sys

import pandas as pd
from fastmcp import FastMCP

from ficusml.ml.predict import RiskPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("telecom-risk-mcp")

mcp = FastMCP("telecom-risk")

_predictor: RiskPredictor | None = None


def _get_predictor() -> RiskPredictor:
    global _predictor
    if _predictor is None:
        logger.info("Incarcare model CatBoost...")
        _predictor = RiskPredictor()
        logger.info("Model incarcat cu succes.")
    return _predictor


# ── Tools ─────────────────────────────────────────────────────────────────────

@mcp.tool()
async def predict_payment_delay(
    state: str,
    account_length: str,
    area_code: str,
    international_plan: str,
    voice_mail_plan: str,
    number_vmail_messages: str,
    total_day_minutes: str,
    total_day_calls: str,
    total_eve_minutes: str,
    total_eve_calls: str,
    total_night_minutes: str,
    total_night_calls: str,
    total_intl_minutes: str,
    total_intl_calls: str,
    number_customer_service_calls: str,
) -> str:
    """Analizeaza profilul unui client telecom si prezice riscul de intarziere la plata abonamentului."""
    logger.info("predict_payment_delay apelat pentru state=%s", state)

    if not state.strip():
        return "Eroare: parametrul 'state' este obligatoriu."
    if not area_code.strip():
        return "Eroare: parametrul 'area_code' este obligatoriu."
    if not international_plan.strip():
        return "Eroare: parametrul 'international_plan' este obligatoriu (yes/no)."
    if not voice_mail_plan.strip():
        return "Eroare: parametrul 'voice_mail_plan' este obligatoriu (yes/no)."

    try:
        df = pd.DataFrame([{
            "state": state.strip(),
            "account_length": int(account_length),
            "area_code": area_code.strip(),
            "international_plan": international_plan.strip(),
            "voice_mail_plan": voice_mail_plan.strip(),
            "number_vmail_messages": int(number_vmail_messages),
            "total_day_minutes": float(total_day_minutes),
            "total_day_calls": int(total_day_calls),
            "total_eve_minutes": float(total_eve_minutes),
            "total_eve_calls": int(total_eve_calls),
            "total_night_minutes": float(total_night_minutes),
            "total_night_calls": int(total_night_calls),
            "total_intl_minutes": float(total_intl_minutes),
            "total_intl_calls": int(total_intl_calls),
            "number_customer_service_calls": int(number_customer_service_calls),
        }])
    except ValueError as exc:
        logger.error("Eroare conversie parametri: %s", exc)
        return f"Eroare: parametri numerici invalizi — {exc}"

    try:
        predictor = _get_predictor()
        result = predictor.predict(df)
    except Exception as exc:
        logger.error("Eroare predictie: %s", exc)
        return f"Eroare la rularea modelului: {exc}"

    prob_yes = result["probabilities"]["yes"]

    if prob_yes >= 0.6:
        risk_level = "RIDICAT"
        recommendation = (
            "Risc RIDICAT: contact proactiv imediat. "
            "Oferta speciala de retentie sau plan de plata flexibil."
        )
    elif prob_yes >= 0.35:
        risk_level = "MEDIU"
        recommendation = (
            "Risc MEDIU: monitorizare atenta. "
            "Trimite reminder preventiv cu 5 zile inainte de scadenta."
        )
    else:
        risk_level = "SCAZUT"
        recommendation = (
            "Risc SCAZUT: nu sunt necesare actiuni imediate. "
            "Client eligibil pentru campanii upsell/cross-sell."
        )

    output = {
        "predictie": result["prediction"],
        "probabilitate_risc": round(prob_yes, 4),
        "probabilitate_ok": round(result["probabilities"]["no"], 4),
        "nivel_risc": risk_level,
        "recomandare": recommendation,
    }

    logger.info("Predictie finalizata: %s (prob_yes=%.4f)", result["prediction"], prob_yes)
    return json.dumps(output, ensure_ascii=False, indent=2)


@mcp.tool()
async def health_check() -> str:
    """Verifica daca modelul ML este antrenat si disponibil pentru predictii."""
    logger.info("health_check apelat")

    base_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../../..")
    )
    model_path = os.path.join(base_dir, "models", "cb_model.cbm")

    if not os.path.exists(model_path):
        return f"INDISPONIBIL: modelul nu a fost gasit la {model_path}. Ruleaza train.py mai intai."

    size_kb = os.path.getsize(model_path) // 1024
    return f"OK: modelul CatBoost este disponibil la {model_path} ({size_kb} KB)."


# ── Resources ─────────────────────────────────────────────────────────────────

@mcp.resource("telecom://dataset/stats")
def get_dataset_stats() -> str:
    """Statistici generale despre setul de date de antrenare telecomunicatii."""
    logger.info("get_dataset_stats apelat")

    base_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../../..")
    )
    csv_path = os.path.join(base_dir, "data", "raw", "telecomunicatii.csv")

    if not os.path.exists(csv_path):
        return json.dumps({"eroare": f"CSV nu a fost gasit la {csv_path}"})

    df = pd.read_csv(csv_path)
    total = len(df)
    yes_count = int((df["payment_delay"] == "yes").sum())
    no_count = int((df["payment_delay"] == "no").sum())

    stats = {
        "dataset": "telecomunicatii.csv",
        "total_inregistrari": total,
        "distributie_target": {
            "payment_delay_yes": yes_count,
            "payment_delay_no": no_count,
            "rata_risc_procent": round(yes_count / total * 100, 2),
        },
        "features_model": {
            "categorice": ["state", "area_code", "international_plan", "voice_mail_plan"],
            "numerice": [
                "account_length", "number_vmail_messages",
                "total_day_minutes", "total_day_calls",
                "total_eve_minutes", "total_eve_calls",
                "total_night_minutes", "total_night_calls",
                "total_intl_minutes", "total_intl_calls",
                "number_customer_service_calls",
            ],
            "excluse_redundante": [
                "total_day_charge", "total_eve_charge",
                "total_night_charge", "total_intl_charge",
            ],
        },
        "observatii": [
            "Dataset dezechilibrat: ~13.8% clienti cu risc de intarziere",
            "international_plan=yes creste semnificativ riscul",
            "number_customer_service_calls corelat pozitiv cu payment_delay",
            "Model: CatBoost cu auto_class_weights=Balanced",
        ],
    }

    return json.dumps(stats, ensure_ascii=False, indent=2)


# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("Pornire Telecom Risk MCP Server (transport=stdio)...")
    mcp.run(transport="stdio")
