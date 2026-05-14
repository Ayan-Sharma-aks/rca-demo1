from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel, Field
from app.embeddings import get_embedding
from app.vector_store import (
    add_to_db,
    query_db,
    clear_session_logs,
    get_kb_by_error_code,
    logs_collection,
)
from app.llm import ask_llm
from app.rca import build_prompt
from app.utils import chunk_text
import uuid
import re
import time

app = FastAPI(
    title="GenAI Patch RCA",
    description="Hackathon prototype: upload logs, run RCA, optional GitHub Actions trigger.",
)

# Latest RCA payload for Swagger/demo (in-memory only).
_last_rca: dict | None = None


def perform_rca(query: str, session_id: str, server_id: str | None) -> dict:
    """
    Core RCA pipeline: embed query → retrieve logs → KB match → LLM → cleanup session logs.
    """
    start_time = time.time()

    t0 = time.time()
    query_embedding = get_embedding(query)
    print(f"[TIME] Embedding: {time.time() - t0:.2f}s")

    t1 = time.time()
    log_results = query_db(query_embedding, session_id, server_id)
    documents = log_results["documents"][0] if log_results["documents"] else []
    log_context = "\n".join([d for d in documents if d.strip()])
    print(f"[TIME] DB Query: {time.time() - t1:.2f}s")

    if not log_context.strip():
        return {
            "answer": "No logs found for the given session. Please upload logs to perform RCA.",
            "context_used": "",
        }

    t2 = time.time()
    if not any(k in log_context.lower() for k in ["failed", "error", "exit code"]):
        if server_id:
            all_logs = logs_collection.get(
                where={
                    "$and": [
                        {"session_id": session_id},
                        {"server_id": server_id},
                    ]
                },
                limit=20,
            )
        else:
            all_logs = logs_collection.get(
                where={"session_id": session_id},
                limit=20,
            )

        extra_docs = all_logs.get("documents", [])

        failure_lines = [
            d
            for d in extra_docs
            if any(k in d.lower() for k in ["failed", "error", "exit code"])
        ][:3]

        if failure_lines:
            log_context += "\n" + "\n".join(failure_lines)

    print(f"[TIME] Failure scan: {time.time() - t2:.2f}s")

    t3 = time.time()
    hex_codes = re.findall(r"0x[0-9a-fA-F]+", log_context)
    exit_codes = re.findall(r"Exit Code:?\s*(-?\d+)", log_context)
    all_codes = list(set(hex_codes + exit_codes))
    print(f"[TIME] Code extraction: {time.time() - t3:.2f}s")

    t4 = time.time()
    matched_kb = []

    for code in all_codes:
        kb_results = get_kb_by_error_code(code)
        if kb_results and kb_results.get("documents"):
            matched_kb.extend(kb_results["documents"])

    log_context = log_context[:1500]

    if matched_kb:
        kb_context = "\n".join(matched_kb[:2])[:600]
        combined_context = f"Logs:\n{log_context}\n\nKnown Issues:\n{kb_context}"
    else:
        combined_context = f"Logs:\n{log_context}"

    print(f"[TIME] KB Match: {time.time() - t4:.2f}s")

    t5 = time.time()
    print("LLM STARTED")

    prompt = build_prompt(combined_context, query)
    answer = ask_llm(prompt)

    print(f"[TIME] LLM: {time.time() - t5:.2f}s")

    clear_session_logs(session_id)

    print(f"[TIME] TOTAL: {time.time() - start_time:.2f}s\n")

    return {
        "answer": answer,
        "context_used": combined_context,
    }


# ---------------------------
# 📥 Upload Logs
# ---------------------------
@app.post("/upload-log")
async def upload_log(
    file: UploadFile = File(...),
    session_id: str = "default",
    server_id: str = "server1",
):
    content = await file.read()
    text = content.decode("utf-8")

    chunks = chunk_text(text)

    for chunk in chunks:
        embedding = get_embedding(chunk)
        add_to_db(chunk, embedding, str(uuid.uuid4()), session_id, server_id)

    return {
        "message": f"{len(chunks)} chunks stored successfully",
    }


# ---------------------------
# 🤖 GitHub Actions / JSON: ingest log text + run RCA in one call
# ---------------------------
class AnalyzeLogRequest(BaseModel):
    log_text: str = Field(..., description="Raw log file contents")
    session_id: str = Field(
        "default",
        description="Use a unique id per run (e.g. gha-${{ github.run_id }}) to avoid collisions.",
    )
    server_id: str = Field("server1", description="Logical server/source label stored in Chroma metadata.")
    query: str = Field(
        "What is the root cause of the patch failure?",
        description="Question passed to the RCA prompt.",
    )


@app.post("/analyze-log")
async def analyze_log(body: AnalyzeLogRequest):
    """
    Accepts plain log text (from CI), chunks + embeds into Chroma, then runs the same RCA path as /ask.
    """
    global _last_rca
    clear_session_logs(body.session_id)

    chunks = chunk_text(body.log_text)
    for chunk in chunks:
        embedding = get_embedding(chunk)
        add_to_db(chunk, embedding, str(uuid.uuid4()), body.session_id, body.server_id)

    _last_rca = perform_rca(body.query, body.session_id, body.server_id)
    return _last_rca


@app.get("/last-rca")
def get_last_rca():
    """Returns the most recent /analyze-log or /ask result (demo helper for Swagger)."""
    if _last_rca is None:
        return {
            "answer": None,
            "context_used": None,
            "message": "No RCA run yet. Call /analyze-log or /ask first.",
        }
    return _last_rca


# ---------------------------
# 🔍 Ask RCA
# ---------------------------
@app.post("/ask")
async def ask_question(
    query: str,
    session_id: str = "default",
    server_id: str = None,
):
    global _last_rca
    _last_rca = perform_rca(query, session_id, server_id)
    return _last_rca
