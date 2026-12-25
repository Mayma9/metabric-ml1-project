"""FastAPI application: /health, /predict and /predict_batch.

Start it with:
    python -m src.api
then open http://127.0.0.1:8001 (interface) or http://127.0.0.1:8001/docs (Swagger).
"""

from __future__ import annotations

import mimetypes
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src import __version__
from src.api.schemas import Batch, BatchPrediction, Health, Patient, Prediction
from src.config import PROJECT_ROOT, load_config
from src.models.predict import Predictor

DESCRIPTION = """Risk of death from breast cancer, estimated from clinical data (METABRIC).

**Student research project, not a medical device.** The score ranks patients by risk; it is not a
probability, and it must not be used for a real medical decision."""


def get_predictor(request: Request) -> Predictor:
    """The model loaded when the API started. Error 503 if there is none."""
    if request.app.state.predictor is None:
        raise HTTPException(503, "Model not loaded: run `python -m src.models.selection`, then restart.")
    return request.app.state.predictor


Model = Annotated[Predictor, Depends(get_predictor)]


def create_app(predictor: Predictor | None = None, interface: Path | None = None) -> FastAPI:
    """Build the application. The tests give their own predictor; otherwise the saved model is loaded.

    `interface` is the folder of the built React interface (default: `api.interface_dir`).
    """
    settings = load_config()["api"]
    interface = interface or PROJECT_ROOT / settings["interface_dir"]

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # the model is loaded once, when the server starts, and not at each request
        app.state.predictor = predictor
        if predictor is None:
            try:
                app.state.predictor = Predictor.load()
            except FileNotFoundError as error:
                print(f"WARNING: {error}")
        yield

    app = FastAPI(title="PrognoGen API", version=__version__, description=DESCRIPTION, lifespan=lifespan)
    app.add_middleware(          # lets the React interface, served on another port, call the API
        CORSMiddleware, allow_origins=settings["allowed_origins"],
        allow_methods=["GET", "POST"], allow_headers=["Content-Type"],
    )

    @app.get("/health", summary="Is the API running and the model loaded?")
    def health(request: Request) -> Health:
        loaded = request.app.state.predictor
        return Health(status="ok" if loaded else "model not loaded", model_loaded=loaded is not None,
                      model_name=loaded.choice["model"] if loaded else None, api_version=__version__)

    @app.post("/predict", summary="Risk of one patient")
    def predict(patient: Patient, model: Model) -> Prediction:
        return Prediction(**model.predict([patient.to_row()])[0])

    @app.post("/predict_batch", summary="Risk of several patients (up to 1,000)")
    def predict_batch(batch: Batch, model: Model) -> BatchPrediction:
        predictions = model.predict([patient.to_row() for patient in batch.patients])
        return BatchPrediction(count=len(predictions), predictions=[Prediction(**p) for p in predictions])

    # last, because it answers every address that is not an endpoint above
    if (interface / "index.html").exists():
        # some Windows computers declare .js as plain text, and the browser then refuses to run it
        mimetypes.add_type("text/javascript", ".js")
        app.mount("/", StaticFiles(directory=interface, html=True), name="interface")
    return app


app = create_app()
