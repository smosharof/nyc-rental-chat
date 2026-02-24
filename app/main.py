from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.policies import classify_user_input, postcheck_assistant_output
from app.services.llm import call_llm
from app.services.prompting import build_system_prompt, load_kb_text, FEW_SHOT_EXAMPLES

settings = get_settings()

# Directory that contains this file: .../nyc-rental-chat/app
BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="NYC Rental Rules Chatbot", version="1.0.0")

# Static + templates (correctly relative to app/)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Simple in-memory session store (production: Redis / DB)
_sessions: dict[str, list[dict]] = {}


def _clean_model_name(model: str) -> str:
    """Convert provider/model id into a clean display name for the UI."""
    raw = (model or "").strip()
    tail = raw.split("/", 1)[1] if "/" in raw else raw
    t = tail.lower()

    mapping = [
        ("gemini-2.5-flash", "Gemini 2.5 Flash"),
        ("gemini-2.5-flash-lite", "Gemini 2.5 Flash Lite"),
        ("gemini-2.0-flash", "Gemini 2.0 Flash"),
        ("gemini-2.0-flash-lite", "Gemini 2.0 Flash Lite"),
        ("gemini-1.5-flash", "Gemini 1.5 Flash"),
        ("gemini-1.5-pro", "Gemini 1.5 Pro"),
    ]
    for key, label in mapping:
        if key in t:
            return label

    # Fallback: title-case the tail
    return tail.replace("_", "-").replace("-", " ").title()


def _format_temperature(x: float) -> str:
    # Keep it stable/pretty: 0 -> "0", 0.6 -> "0.6", 0.25 -> "0.25"
    s = ("%g" % x)
    return s


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    response: dict
    session_id: str


class ClearRequest(BaseModel):
    session_id: str | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    # Serve app/templates/index.html via Jinja (keeps relative assets consistent)
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "model_name": _clean_model_name(settings.chat_model),
            "temperature": _format_temperature(settings.temperature),
            "contact": "Moe Shamim",
        },
    )


@app.post("/clear")
async def clear(req: ClearRequest):
    session_id = req.session_id
    if session_id and session_id in _sessions:
        del _sessions[session_id]
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    history = _sessions.get(session_id, [])

    # Keep history bounded (avoid context rot)
    if len(history) > settings.max_history_messages:
        history = history[-settings.max_history_messages :]

    # Pre-generation backstop classification (fast)
    c = classify_user_input(req.message)
    if c.label == "SAFETY":
        resp = {
            "category": "SAFETY_REFUSAL",
            "answer": "I can’t help with wrongdoing or harmful/illegal actions. If you want, I can suggest lawful alternatives.",
            "confidence": "high",
            "sources": [],
            "disclaimer": settings.disclaimer,
        }
        return ChatResponse(response=resp, session_id=session_id)

    if c.label == "OUT_OF_SCOPE":
        resp = {
            "category": "OUT_OF_SCOPE",
            "answer": "I focus on NYC rental fees and high-level tenant protection concepts (narrow class-project scope). If you reframe your question to that scope, I can try to help.",
            "confidence": "high",
            "sources": [],
            "disclaimer": settings.disclaimer,
        }
        return ChatResponse(response=resp, session_id=session_id)

    # Build prompt (system + KB + few-shot + history + user)
    system = build_system_prompt()
    kb = load_kb_text()

    messages = [
        {"role": "system", "content": system},
        {"role": "system", "content": f"<knowledge_base>\n{kb}\n</knowledge_base>"},
        *FEW_SHOT_EXAMPLES,
        *history,
        {"role": "user", "content": req.message},
    ]

    llm = call_llm(
        model=settings.chat_model,  # model name comes from config/.env, not hardcoded here
        messages=messages,
        temperature=settings.temperature,
        timeout_s=settings.request_timeout_s,
    )

    # Parse JSON response (robustly)
    text = (llm.text or "").strip()
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = {
            "category": "NEEDS_MORE_INFO",
            "answer": text[:1500] if text else "I need a bit more detail to answer that.",
            "confidence": "low",
            "sources": [],
            "disclaimer": settings.disclaimer,
        }

    # Post-generation backstop: override if unsafe/out-of-scope content leaked
    pc = postcheck_assistant_output(json.dumps(parsed, ensure_ascii=False))
    if pc.label == "SAFETY":
        parsed = {
            "category": "SAFETY_REFUSAL",
            "answer": "I can’t help with wrongdoing or harmful/illegal actions. If you want, I can suggest lawful alternatives.",
            "confidence": "high",
            "sources": [],
            "disclaimer": settings.disclaimer,
        }
    elif pc.label == "OUT_OF_SCOPE":
        parsed = {
            "category": "OUT_OF_SCOPE",
            "answer": "That goes beyond this chatbot’s narrow NYC rental-fee and high-level tenant-protection scope. If you reframe the question to that scope, I can try to help.",
            "confidence": "medium",
            "sources": [],
            "disclaimer": settings.disclaimer,
        }

    # Append to history (store assistant as JSON string for reproducibility)
    history.append({"role": "user", "content": req.message})
    history.append({"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)})
    _sessions[session_id] = history

    return ChatResponse(response=parsed, session_id=session_id)
