import csv
import io
import json
import re

from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Form
)

from pydantic import BaseModel, Field

from core.supervised_prediction import (
    load_supervised_model,
    predict_supervised
)


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUTS_DIR = BASE_DIR / "outputs"

MAX_ROWS = 10000
MAX_COLUMNS = 100
MAX_FILE_BYTES = 20 * 1024 ** 2

MODEL_LOCK = Lock()


app = FastAPI(
    title="Agentic AI Data Scientist API",
    description=(
        "REST API for automated machine learning "
        "and saved-model predictions."
    ),
    version="2.0.0"
)


class PredictionRequest(BaseModel):

    run_id: str

    records: list[
        dict[str, str | int | float | bool | None]
    ] = Field(
        min_length=1,
        max_length=MAX_ROWS
    )


def json_converter(value):

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Unsupported type: {type(value).__name__}"
    )


def make_json_safe(data):

    return json.loads(
        json.dumps(
            data,
            default=json_converter,
            allow_nan=False
        )
    )


def discover_models():

    models = []

    for category in ["agentic", "supervised"]:

        root = OUTPUTS_DIR / category

        if not root.is_dir():
            continue

        for path in root.glob("run_*/model.joblib"):

            if not path.is_file():
                continue

            if not path.resolve().is_relative_to(
                root.resolve()
            ):
                continue

            if not re.fullmatch(
                r"run_[0-9a-f]{12}",
                path.parent.name
            ):
                continue

            models.append({
                "run_id": path.parent.name,
                "workflow": category,
                "path": path
            })

    return models


def resolve_model_path(run_id):

    if not re.fullmatch(
        r"run_[0-9a-f]{12}",
        run_id
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid model run ID"
        )

    matches = [
        model["path"]
        for model in discover_models()
        if model["run_id"] == run_id
    ]

    if not matches:

        raise HTTPException(
            status_code=404,
            detail="Saved model not found"
        )

    if len(matches) > 1:

        raise HTTPException(
            status_code=409,
            detail="Duplicate model run ID"
        )

    return matches[0]


def validate_dataframe(df, feature_columns):

    if df.empty:

        raise HTTPException(
            status_code=400,
            detail="Prediction dataset is empty"
        )

    if len(df) > MAX_ROWS:

        raise HTTPException(
            status_code=400,
            detail=f"Maximum rows: {MAX_ROWS}"
        )

    if len(df.columns) > MAX_COLUMNS:

        raise HTTPException(
            status_code=400,
            detail=f"Maximum columns: {MAX_COLUMNS}"
        )

    if df.columns.has_duplicates:

        raise HTTPException(
            status_code=400,
            detail="Duplicate column names"
        )

    missing = [
        column
        for column in feature_columns
        if column not in df.columns
    ]

    if missing:

        raise HTTPException(
            status_code=400,
            detail={
                "message": "Missing required features",
                "missing_features": missing
            }
        )

    extra = [
        column
        for column in df.columns
        if column not in feature_columns
    ]

    X = df.loc[:, feature_columns].copy()

    return X, extra


def execute_predictions(
    run_id,
    df,
    supplied_records=None
):

    model_path = resolve_model_path(run_id)

    try:

        with MODEL_LOCK:

            bundle = load_supervised_model(
                model_path
            )

            features = list(
                bundle["feature_columns"]
            )

            if supplied_records is not None:

                for index, record in enumerate(
                    supplied_records
                ):

                    missing = [
                        feature
                        for feature in features
                        if feature not in record
                    ]

                    if missing:

                        raise HTTPException(
                            status_code=400,
                            detail={
                                "record": index + 1,
                                "missing_features": missing
                            }
                        )

            X, ignored = validate_dataframe(
                df,
                features
            )

            predictions = predict_supervised(
                bundle,
                X
            )

            if len(predictions) != len(df):

                raise RuntimeError(
                    "Prediction count mismatch"
                )

            response = {
                "status": "completed",

                "run_id": run_id,

                "model": bundle.get(
                    "configuration", {}
                ).get("model"),

                "problem_type":
                    bundle["problem_type"],

                "total_predictions":
                    len(predictions),

                "ignored_columns": ignored,

                "model_retrained": False,

                "predictions": json.loads(
                    predictions.to_json(
                        orient="records",
                        double_precision=15
                    )
                )
            }

            return make_json_safe(response)

    except HTTPException:
        raise

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail="Model prediction failed"
        ) from error


@app.get("/")
def home():

    return {
        "application":
            "Agentic AI Data Scientist",

        "version": "2.0.0",

        "status": "running",

        "documentation": "/docs",

        "supported_problems": [
            "binary_classification",
            "multiclass_classification",
            "regression"
        ]
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",

        "available_models":
            len(discover_models())
    }


@app.get("/models")
def list_models():

    models = discover_models()

    return {
        "total_models": len(models),

        "models": [
            {
                "run_id": model["run_id"],
                "workflow": model["workflow"]
            }
            for model in models
        ]
    }


@app.get("/models/{run_id}")
def model_information(run_id: str):

    model_path = resolve_model_path(run_id)

    try:

        with MODEL_LOCK:

            bundle = load_supervised_model(
                model_path
            )

            configuration = bundle.get(
                "configuration", {}
            )

            labels = bundle.get(
                "class_labels"
            )

            return make_json_safe({
                "run_id": run_id,

                "model": configuration.get(
                    "model"
                ),

                "problem_type":
                    bundle["problem_type"],

                "target_column":
                    bundle.get("target_column"),

                "required_features":
                    list(bundle["feature_columns"]),

                "class_labels":
                    list(labels)
                    if labels is not None
                    else None,

                "configuration": configuration
            })

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail="Unable to load model metadata"
        ) from error


@app.post("/predict")
def predict_json(request: PredictionRequest):

    if any(
        len(record) > MAX_COLUMNS
        for record in request.records
    ):

        raise HTTPException(
            status_code=400,
            detail="Too many input columns"
        )

    df = pd.DataFrame(request.records)

    return execute_predictions(
        request.run_id,
        df,
        supplied_records=request.records
    )


@app.post("/predict/csv")
def predict_csv(
    run_id: str = Form(...),
    file: UploadFile = File(...)
):

    try:

        if not (file.filename or "").lower().endswith(
            ".csv"
        ):

            raise HTTPException(
                status_code=400,
                detail="Only CSV files are supported"
            )

        content = file.file.read(
            MAX_FILE_BYTES + 1
        )

        if len(content) > MAX_FILE_BYTES:

            raise HTTPException(
                status_code=413,
                detail="Maximum CSV size is 20 MB"
            )

        decoded = content.decode("utf-8-sig")

        reader = csv.reader(
            io.StringIO(decoded)
        )

        headers = next(reader, [])

        if not headers:

            raise HTTPException(
                status_code=400,
                detail="CSV header is missing"
            )

        if len(headers) != len(set(headers)):

            raise HTTPException(
                status_code=400,
                detail="Duplicate CSV headers"
            )

        if len(headers) > MAX_COLUMNS:

            raise HTTPException(
                status_code=400,
                detail="Too many CSV columns"
            )

        df = pd.read_csv(
            io.StringIO(decoded),
            nrows=MAX_ROWS + 1
        )

        return execute_predictions(
            run_id,
            df
        )

    except HTTPException:
        raise

    except (
        UnicodeError,
        ValueError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError
    ) as error:

        raise HTTPException(
            status_code=400,
            detail="Invalid CSV file"
        ) from error

    finally:

        file.file.close()