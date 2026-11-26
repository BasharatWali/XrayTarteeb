"""REST API for other services in the hospital system (HIS, RIS, orchestration).

Bind it to the hospital network only. Every /v1 call needs an X-API-Key header
matching the environment variable named in api.api_key_env. The app refuses to
start without a key unless api.require_api_key is false (local testing only).
Requests whose Content-Length exceeds the upload limit are rejected before the
body is read; put a reverse proxy with a body-size limit in front for chunked
uploads.
"""

from __future__ import annotations

import hmac
import os

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from .. import __version__
from ..config import Settings
from ..engine import sort_key
from ..integrations.fhir import to_bundle
from ..schemas import DISCLAIMER, SCHEMA_VERSION, Review, TriageResult
from ..service import TriageService
from ..worklist import WorklistItem


def create_app(settings: Settings | None = None, service: TriageService | None = None) -> FastAPI:
    settings = settings or (service.settings if service else Settings.load())
    svc = service or TriageService(settings)
    api_key = os.environ.get(settings.api.api_key_env) or None
    if api_key is None and settings.api.require_api_key:
        raise RuntimeError(
            f"Set {settings.api.api_key_env} to an API key before starting the API "
            "(or set api.require_api_key: false for local testing only)."
        )
    max_bytes = settings.api.max_upload_mb * 1024 * 1024
    max_request = max_bytes * settings.api.max_files

    def auth(x_api_key: str | None = Header(None)):
        if api_key and not hmac.compare_digest(x_api_key or "", api_key):
            raise HTTPException(401, "invalid or missing X-API-Key")

    app = FastAPI(title="XrayTarteeb", version=__version__, description=DISCLAIMER)
    v1 = [Depends(auth)]

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > max_request:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        return await call_next(request)

    def _get(result_id: str) -> TriageResult:
        r = svc.worklist.get(result_id)
        if r is None:
            raise HTTPException(404, "result not found")
        return r

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/v1/info", dependencies=v1)
    def info():
        th = svc.engine.thresholds
        return {
            "schema_version": SCHEMA_VERSION,
            "model": svc.engine.model_info().model_dump(),
            "mode": th.mode,
            "thresholds": {"tb_high": th.tb_high, "tb_urgent": th.tb_urgent,
                           "abnormality": th.abnormality, "source": th.source},
            **({"urgency_tiers_draft": th.urgency_tiers} if th.mode == "general" else {}),
            "disclaimer": DISCLAIMER,
        }

    @app.post("/v1/triage", response_model=list[TriageResult], dependencies=v1)
    async def triage(files: list[UploadFile] = File(...)):
        if len(files) > settings.api.max_files:
            raise HTTPException(413, f"at most {settings.api.max_files} files per request")
        # Validate every file before storing any, so a request either fully succeeds or changes nothing.
        # File names are not echoed in errors: they can contain patient names.
        for i, f in enumerate(files, 1):
            if f.size is not None and f.size > max_bytes:
                raise HTTPException(413, f"file {i} is larger than {settings.api.max_upload_mb} MB")
        results = []
        for f in files:
            data = await f.read(max_bytes + 1)
            out = await run_in_threadpool(svc.process, data[:max_bytes], f.filename, "api")
            results.append(out.result)
        return sorted(results, key=sort_key)

    @app.get("/v1/worklist", response_model=list[WorklistItem], dependencies=v1)
    def worklist(status: str = Query("pending", pattern="^(pending|reviewed)$"), limit: int = Query(200, le=5000)):
        return svc.worklist.items(status=status, limit=limit)

    @app.get("/v1/results/{result_id}", response_model=TriageResult, dependencies=v1)
    def result(result_id: str):
        return _get(result_id)

    @app.get("/v1/results/{result_id}/fhir", dependencies=v1)
    def fhir(result_id: str, transaction: bool = False):
        return to_bundle(_get(result_id), transaction=transaction)

    @app.get("/v1/results/{result_id}/{kind}.png", dependencies=v1)
    def preview(result_id: str, kind: str):
        if kind not in ("overlay", "image"):
            raise HTTPException(404)
        path = svc.worklist.preview_path(result_id, kind)
        if path is None:
            raise HTTPException(404, "no preview stored")
        return FileResponse(path, media_type="image/png")

    @app.post("/v1/results/{result_id}/review", dependencies=v1)
    def review(result_id: str, body: Review):
        if not svc.review(result_id, body):
            raise HTTPException(404, "result not found")
        return {"status": "recorded"}

    @app.get("/v1/stats", dependencies=v1)
    def stats():
        return svc.worklist.stats()

    return app
