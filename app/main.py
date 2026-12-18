from fastapi import FastAPI
import joblib
import json
from pathlib import Path
from contextlib import asynccontextmanager

from pydantic import BaseModel, Field, StringConstraints
from typing import Literal
from datetime import datetime
import pandas as pd


from guardrails.input_guard import check_prompt_injection
from guardrails.output_guard import check_output

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import (
    request_validation_exception_handler
)

from app.PartD_rag_assistant import (
    answer,
    load_threshold,
    REFUSAL_MESSAGE
)

from typing import Annotated

from time import perf_counter
from fastapi import HTTPException
from mlops.monitoring import monitor



BASE_PATH = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_PATH/"models/"
ETA_MODEL_VERSION = "1.0.0"
CANCEL_MODEL_VERSION = "1.0.0"
DATA_DIR = BASE_PATH/"data"
# --------------------------------------------------
# Support assistant request schema
# --------------------------------------------------

class SupportRequest(BaseModel):
    question: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1)
    ]


class OrderRequest(BaseModel):

    customer_id: int
    restaurant_id: int
    order_ts: datetime
    city: Literal[
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune"
    ]
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(gt=0)
    prep_time_min : float= Field(ge=0)
    rider_load: float= Field(ge=0)
    weather:Literal["rain","heavy_rain","clear"]
    payment_mode:str
    promo_used: Literal[0,1]
    is_value_outlier:bool

# --------------------------------------------------
# Convert API request into model input
# --------------------------------------------------

def prepare_model_input(order: OrderRequest):

    input_data = order.model_dump()

    input_df = pd.DataFrame([input_data])

    return input_df


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.eta_model = joblib.load(
    MODELS_DIR / "eta_pipeline.joblib")

    app.state.cancel_model = joblib.load(
    MODELS_DIR / "cancel_pipeline.joblib")


       # Load cancellation threshold
    with open(
        MODELS_DIR / "cancel_threshold.json",
        "r",
        encoding="utf-8"
        ) as f:
        app.state.cancel_metadata = json.load(f)

        app.state.cancel_threshold = float(
        app.state.cancel_metadata["threshold"]
        )

        print("Cancellation threshold:", app.state.cancel_threshold)

        print("All model artefacts loaded successfully")

        yield

        # Shutdown logic
        print("Application shutting down")

app = FastAPI(
    title="Zomato Order Intelligence Platform",
    version="1.0.0",
    lifespan = lifespan
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError
):

    endpoint = request.url.path

    prediction_versions = {
        "/predict/eta": ETA_MODEL_VERSION,
        "/predict/cancel-risk": CANCEL_MODEL_VERSION
    }

    if endpoint in prediction_versions:

        monitor.record_error(
            endpoint=endpoint,
            model_version=prediction_versions[endpoint],
            latency_ms=(
                perf_counter()
                - request.state.start_time
            ) * 1000,
            error_type="RequestValidationError"
        )

    return await request_validation_exception_handler(
        request,
        exc
    )

@app.middleware("http")
async def request_timer(request: Request, call_next):

    request.state.start_time = perf_counter()

    return await call_next(request)


@app.get("/")
def welcome():
    return{
    "message": "Welcome to Zomato Order Intelligence Platform"
    }

@app.get("/health")
def health():
    return{ "status":"ok" }

# --------------------------------------------------
# Model information endpoint
# --------------------------------------------------

@app.get("/info")
def model_info():

    return {
        "eta_model": {

            "model_name": type(
                app.state.eta_model.named_steps["model"]
            ).__name__,

            "model_version": ETA_MODEL_VERSION,

            "input_features":
                app.state.eta_model.feature_names_in_.tolist(),

            "transformed_features":
                app.state.eta_model.named_steps[
                    "preprocessor"
                ].get_feature_names_out().tolist()
        },

        "cancel_model": {
            "model_name": type(
               app.state.cancel_model.named_steps["model"]
            ).__name__,
            
            "model_version": CANCEL_MODEL_VERSION,
            
            "input_features":
                app.state.cancel_model.feature_names_in_.tolist(),
            
            "transformed_features":
                app.state.cancel_model.named_steps[
                "preprocessor"
                ].get_feature_names_out().tolist(),
            
            "threshold":app.state.cancel_threshold
        }
    }

# --------------------------------------------------
# ETA prediction endpoint
# --------------------------------------------------
@app.post("/predict/eta")
def predict_eta(order: OrderRequest):

    start_time = perf_counter()

    try:

        input_df = prepare_model_input(order)

        output = app.state.eta_model.predict(
            input_df
        )

        eta_minutes = float(output[0])

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        # Record structured prediction log
        monitor.record_prediction(
            endpoint="/predict/eta",
            model_version=ETA_MODEL_VERSION,
            prediction=eta_minutes,
            confidence=None,
            latency_ms=latency_ms
        )

        return {
            "eta_minutes": eta_minutes,
            "model_version": ETA_MODEL_VERSION
        }

    except Exception as exc:

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        monitor.record_error(
            endpoint="/predict/eta",
            model_version=ETA_MODEL_VERSION,
            latency_ms=latency_ms,
            error_type=type(exc).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="ETA prediction failed"
        ) from exc


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderRequest):

    start_time = perf_counter()

    try:

        input_df = prepare_model_input(order)

        output = app.state.cancel_model.predict_proba(
            input_df
        )

        cancel_prob = float(output[0, 1])

        threshold = app.state.cancel_threshold

        flag = int(cancel_prob >= threshold)

        # Probability assigned to the flagged class
        confidence = (
            cancel_prob
            if flag == 1
            else 1 - cancel_prob
        )

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        monitor.record_prediction(
            endpoint="/predict/cancel-risk",

            model_version=CANCEL_MODEL_VERSION,

            prediction={
                "cancel_probability": cancel_prob,
                "flag": flag,
                "threshold": threshold
            },

            confidence=confidence,

            latency_ms=latency_ms,

            cancel_flag=flag
        )

        return {
            "cancel_probability": cancel_prob,
            "flag": flag,
            "threshold": threshold,
            "model_version": CANCEL_MODEL_VERSION
        }

    except Exception as exc:

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        monitor.record_error(
            endpoint="/predict/cancel-risk",
            model_version=CANCEL_MODEL_VERSION,
            latency_ms=latency_ms,
            error_type=type(exc).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Cancellation prediction failed"
        ) from exc




@app.post("/support/ask")
def support_ask(request: SupportRequest):

    # Step 1: Extract customer question
    question = request.question

    # Step 2: Execute input guardrail
    input_result = check_prompt_injection(question)

    # Step 3: Refuse prompt injection attempts
    if input_result["injection_detected"]:

        return {
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "sources": [],
            "similarity": None,
            "threshold": load_threshold(),
            "generation_called": False,
            "guardrails": {
                "input_guard": "blocked",
                "threshold_guard": "not_executed",
                "output_guard": "not_executed"
            }
        }

        # Step 3: Refuse prompt injection attempts
    if input_result["injection_detected"]:

        return {
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "sources": [],
            "similarity": None,
            "threshold": load_threshold(),
            "generation_called": False,
            "guardrails": {
                "input_guard": "blocked",
                "threshold_guard": "not_executed",
                "output_guard": "not_executed"
            }
        }
    # Step 4: Execute existing RAG pipeline
    rag_result = answer(question)    

    # Step 5: Handle threshold or retrieval refusal
    if rag_result["refused"]:

        threshold_status = (
            "blocked"
            if rag_result["similarity"] < rag_result["threshold"]
            else "passed"
        )

        return {
            **rag_result,
            "guardrails": {
                "input_guard": "passed",
                "threshold_guard": threshold_status,
                "output_guard": "not_executed"
            }
        }
    # Step 6: Execute output guardrail
    output_result = check_output(rag_result["answer"])

    # Step 7: Return final sanitized response
    return {
        **rag_result,
        "answer": output_result["sanitized_text"],
        "guardrails": {
            "input_guard": "passed",
            "threshold_guard": "passed",
            "output_guard": (
                "sanitized"
                if output_result["modified"]
                else "passed"
            ),
            "emails_masked": output_result["emails_masked"],
            "phones_masked": output_result["phones_masked"],
            "cards_masked": output_result["cards_masked"],
            "links_removed": output_result["links_removed"]
        }
    }

@app.get("/metrics")
def get_monitoring_metrics():

    return monitor.get_metrics()

