import asyncio
import hashlib
import hmac
import json
import logging
import os

import httpx
from fastapi import FastAPI, HTTPException, Request
from prefect.deployments import run_deployment
from prefect.exceptions import ObjectNotFound

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
MAX_BODY = 2 * 1024 * 1024
LOGGER = logging.getLogger(__name__)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/webhook")
async def webhook(request: Request):
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET")
    repository = os.environ.get("GITHUB_REPOSITORY")
    if not secret or not repository or not os.environ.get("PREFECT_API_URL"):
        raise HTTPException(status_code=503, detail="Récepteur à configurer.")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY:
            raise HTTPException(status_code=413, detail="Requête trop volumineuse.")
        body.extend(chunk)

    expected = (
        b"sha256=" + hmac.new(secret.encode(), body, "sha256").hexdigest().encode()
    )
    signature = request.headers.get("X-Hub-Signature-256", "").encode()
    if not hmac.compare_digest(expected, signature):
        raise HTTPException(status_code=401, detail="Signature invalide.")

    event = request.headers.get("X-GitHub-Event")
    if event == "ping":
        return {"status": "pong"}
    if event != "push":
        return {"status": "ignored"}

    try:
        payload = json.loads(body)
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(status_code=400, detail="JSON invalide.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("repository"), dict):
        raise HTTPException(status_code=400, detail="Événement GitHub invalide.")
    if (
        payload["repository"].get("full_name") != repository
        or payload.get("ref") != "refs/heads/main"
        or payload.get("deleted") is True
    ):
        return {"status": "ignored"}

    # Le corps signé identifie la livraison même si elle est renvoyée.
    key = "github-" + hashlib.sha256(body).hexdigest()
    try:
        run = await asyncio.wait_for(
            run_deployment(
                "code/ml-pipeline-code",
                timeout=0,
                idempotency_key=key,
                as_subflow=False,
            ),
            timeout=5,
        )
    except (TimeoutError, httpx.HTTPError, ObjectNotFound) as exc:
        LOGGER.exception("Échec de la demande de lancement auprès de Prefect")
        raise HTTPException(status_code=503, detail="Prefect indisponible.") from exc

    return {"status": "queued", "flow_run_id": str(run.id)}

