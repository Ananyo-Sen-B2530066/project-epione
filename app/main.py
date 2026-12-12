from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .backend.inference import ROOT, ResearchModel
from .backend.language import summarize
from .backend.guardrails import count, screen, status
from .backend.knowledge import graph, retrieve


@asynccontextmanager
async def lifespan(app):
    app.state.model = ResearchModel()
    yield

app = FastAPI(
    title="Diabetes Readmission Prediction API",
    description="Federated learning-based 30-day readmission prediction",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {
        "message": "Diabetes Readmission Prediction API",
        "status": "running"
    }

@app.get("/health")
def health():
    return {"status": "healthy", "checkpoint": app.state.model.evidence["checkpoint_sha256"]}


class Encounter(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    features: dict[str, str | int] = Field(default_factory=dict, max_length=52)


@app.get("/api/schema")
def schema():
    return app.state.model.fields


class LiteratureQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=2, max_length=240)


@app.get("/api/knowledge")
def knowledge():
    return graph()


@app.post("/api/knowledge/search")
def search_literature(request: LiteratureQuery):
    if screen(request.query):
        count("blocked_search")
        raise HTTPException(422, "This input was blocked by the research query filter.")
    if len(request.query.strip()) < 2:
        raise HTTPException(422, "Enter a research concept.")
    results = retrieve(request.query)
    count("accepted_search")
    return {"evidence": results}


@app.get("/api/security")
def security():
    return status()


def analysis(encounter, include_shap=False):
    model = app.state.model
    try:
        result = model.predict(encounter.features)
        if include_shap:
            result.update(model.attribution(model.encode(encounter.features)))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return result


@app.post("/api/predict")
def predict(encounter: Encounter):
    return analysis(encounter)


@app.post("/api/shap")
def explain(encounter: Encounter):
    return analysis(encounter, include_shap=True)


@app.post("/api/narrative")
def narrative(encounter: Encounter):
    # Recompute rather than trusting browser-supplied factors or free-form prompts.
    return summarize(analysis(encounter, include_shap=True)["factors"])


dist = ROOT / "app/frontend/dist"
if (dist / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="dashboard-assets")

    @app.get("/workspace", include_in_schema=False)
    def workspace():
        return FileResponse(dist / "index.html")
