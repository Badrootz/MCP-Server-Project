from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Input features for the payment-delay classifier.

    Matches the 15 columns the CatBoost model is trained on (the four
    *_charge columns are intentionally excluded).
    """

    state: str = Field(..., examples=["KS"])
    account_length: int = Field(..., ge=0, examples=[128])
    area_code: str = Field(..., examples=["area_code_415"])
    international_plan: str = Field(..., pattern="^(yes|no)$", examples=["no"])
    voice_mail_plan: str = Field(..., pattern="^(yes|no)$", examples=["yes"])
    number_vmail_messages: int = Field(..., ge=0, examples=[25])
    total_day_minutes: float = Field(..., ge=0, examples=[265.1])
    total_day_calls: int = Field(..., ge=0, examples=[110])
    total_eve_minutes: float = Field(..., ge=0, examples=[197.4])
    total_eve_calls: int = Field(..., ge=0, examples=[99])
    total_night_minutes: float = Field(..., ge=0, examples=[244.7])
    total_night_calls: int = Field(..., ge=0, examples=[91])
    total_intl_minutes: float = Field(..., ge=0, examples=[10.0])
    total_intl_calls: int = Field(..., ge=0, examples=[3])
    number_customer_service_calls: int = Field(..., ge=0, examples=[1])


class Probabilities(BaseModel):
    no: float = Field(..., ge=0.0, le=1.0)
    yes: float = Field(..., ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """Mirrors RiskPredictor.predict() output exactly."""

    prediction: str = Field(..., examples=["yes"])
    probabilities: Probabilities
