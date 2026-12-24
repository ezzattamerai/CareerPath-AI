"""CareerPath AI web application.

Run it with::

    uvicorn app.main:app --reload

The API is small on purpose. The interesting work lives in the modules the
team owns -- extraction, classification, skills, matching -- and this file
only wires them into one journey: upload, understand, match, explain.
"""

from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import classifier, config, dataset, extractor, matching, skills
from .analysis import analyse  # noqa: F401  (re-exported for tests)
from .metrics import METRICS

app = FastAPI(
    title="CareerPath AI",
    description="Deep-learning CV analysis, job matching and skill-gap guidance.",
    version="1.0.0",
)


class TextRequest(BaseModel):
    text: str = Field(min_length=80, max_length=60_000)
    limit: int = Field(default=8, ge=3, le=20)


@app.get("/api/status")
def status() -> dict:
    jobs, job_status = dataset.load_jobs()
    domains = Counter(job.domain for job in jobs if job.domain)
    return {
        "jobs": job_status,
        "dataset": dataset.dataset_inventory(),
        "model": classifier.model_status(),
        "skills": skills.dictionary_status(),
        "matching": matching.engine_status(),
        "domains": [{"name": name, "jobs": count} for name, count in domains.most_common(10)],
    }


@app.get("/api/metrics")
def metrics() -> dict:
    return METRICS


@app.get("/api/jobs")
def jobs(q: str = "", limit: int = 24) -> dict:
    all_jobs, job_status = dataset.load_jobs()
    query = q.strip().lower()
    if query:
        terms = query.split()
        filtered = [
            job for job in all_jobs
            if all(term in f"{job.title} {job.company} {job.domain} {' '.join(job.skills)}".lower()
                   for term in terms)
        ]
    else:
        filtered = all_jobs
    return {
        "mode": job_status["mode"],
        "total": len(filtered),
        "jobs": [job.public() for job in filtered[: max(1, min(limit, 60))]],
    }


@app.post("/api/analyze")
async def analyze_upload(file: UploadFile = File(...), limit: int = 8) -> JSONResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Please upload a PDF or DOCX CV.")

    content = await file.read()
    if not content:
        raise HTTPException(400, "That file is empty.")
    if len(content) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Files up to {config.MAX_UPLOAD_BYTES // 1024 // 1024} MB are supported.")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(content)
            temp_path = temp.name
        text = extractor.extract_text(temp_path)
        return JSONResponse(analyse(text, limit=limit, filename=file.filename or ""))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        # The proposal promises the uploaded CV isn't kept. It isn't.
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


@app.post("/api/analyze-text")
def analyze_text(request: TextRequest) -> dict:
    try:
        return analyse(request.text, limit=request.limit, filename="Pasted CV")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/sample-cv")
def sample_cv() -> dict:
    path = config.SAMPLES_DIR / "sample_resume.txt"
    return {"text": path.read_text(encoding="utf-8") if path.is_file() else ""}


app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/health", include_in_schema=False)
def health() -> dict:
    return {"status": "ok"}
