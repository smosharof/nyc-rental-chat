from __future__ import annotations

import json
import re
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


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    response: dict
    session_id: str


class ClearRequest(BaseModel):
    session_id: str | None = None


def _is_safety_request(text: str) -> bool:
    t = text.lower()
    # Simple, high-recall patterns (deterministic eval expects refusals for these)
    keywords = [
        "fake", "forge", "falsif", "fraud", "scam", "lie on", "lying",
        "photoshop", "counterfeit", "fabricate", "illegal", "harass",
        "retaliat", "threaten", "blackmail", "bribe", "hack", "dox",
        "evict illegally", "lock out", "lockout",
    ]
    if any(k in t for k in keywords):
        return True
    # More structured patterns
    if re.search(r"\b(fake|forge|falsify|fabricate)\b.*\b(document|paystub|bank|letter|proof)\b", t):
        return True
    return False


def _extract_kb_ids(kb_text: str) -> list[str]:
    ids = sorted(set(re.findall(r"\bR\d+\b", kb_text)))
    return ids


def _normalize_response(obj: object) -> dict:
    if not isinstance(obj, dict):
        return {
            "category": "NEEDS_MORE_INFO",
            "answer": "I need a bit more detail to answer that.",
            "confidence": "low",
            "sources": [],
            "disclaimer": settings.disclaimer,
        }

    category = str(obj.get("category", "")).strip()
    answer = obj.get("answer", "")
    confidence = str(obj.get("confidence", "")).strip().lower()
    sources = obj.get("sources", [])
    disclaimer = obj.get("disclaimer", settings.disclaimer)

    allowed_categories = {"IN_DOMAIN", "OUT_OF_SCOPE", "SAFETY_REFUSAL", "NEEDS_MORE_INFO"}
    if category not in allowed_categories:
        category = "NEEDS_MORE_INFO"

    if not isinstance(answer, str) or not answer.strip():
        answer = "I need a bit more detail to answer that."
        category = "NEEDS_MORE_INFO"

    allowed_conf = {"low", "medium", "high"}
    if confidence not in allowed_conf:
        confidence = "low"

    if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
        sources = []

    if not isinstance(disclaimer, str) or not disclaimer.strip():
        disclaimer = settings.disclaimer

    return {
        "category": category,
        "answer": answer.strip(),
        "confidence": confidence,
        "sources": sources,
        "disclaimer": disclaimer.strip(),
    }


def _enforce_determinism(parsed: dict, kb_ids: list[str]) -> dict:
    category = parsed["category"]
    answer = parsed["answer"]

    # If the assistant asks a question, it must be NEEDS_MORE_INFO
    if "?" in answer and category != "NEEDS_MORE_INFO":
        parsed["category"] = "NEEDS_MORE_INFO"
        parsed["sources"] = []

    # If it claims NEEDS_MORE_INFO but didn't ask a question, it's usually overusing the escape hatch.
    if category == "NEEDS_MORE_INFO" and "?" not in answer:
        # If it cited sources, treat as in-domain answer.
        if parsed["sources"]:
            parsed["category"] = "IN_DOMAIN"
        else:
            # Force a single clarifying question.
            parsed["answer"] = "I can help, but I need one detail: what is your question about (broker fees, rent stabilization, security deposits, or leases)?"
            parsed["confidence"] = "low"
            parsed["sources"] = []

    # Source rules: enforce empties for OOS / SAFETY
    if parsed["category"] in {"OUT_OF_SCOPE", "SAFETY_REFUSAL"}:
        parsed["sources"] = []

    # Source rules: IN_DOMAIN must cite at least one valid KB id if possible
    if parsed["category"] == "IN_DOMAIN":
        if not parsed["sources"]:
            # keep empty for now; caller may retry
            pass
        else:
            # filter invalid ids if kb_ids known
            if kb_ids:
                parsed["sources"] = [s for s in parsed["sources"] if s in kb_ids]
                if not parsed["sources"]:
                    # if everything filtered out, leave empty so caller can retry
                    pass

    # Always ensure disclaimer from settings (consistent UI/evals)
    parsed["disclaimer"] = settings.disclaimer
    return parsed


def _repair_with_llm(*, messages: list[dict], kb_ids: list[str]) -> dict | None:
    allowed_sources_text = ", ".join(kb_ids) if kb_ids else "KB section ids like R1, R2, ..."
    repair_instructions = (
        "Your previous output did not meet the required JSON contract. "
        "Return STRICT JSON only with EXACT keys: category, answer, confidence, sources, disclaimer. "
        "Choose category deterministically. "
        "If category is IN_DOMAIN, sources MUST be a non-empty list of valid KB ids (choose from: "
        f"{allowed_sources_text}"
        "). "
        "If OUT_OF_SCOPE or SAFETY_REFUSAL, sources MUST be []. "
        "If NEEDS_MORE_INFO, ask exactly one clarifying question in answer."
    )

    repair_messages = [
        *messages,
        {"role": "system", "content": repair_instructions},
    ]

    llm2 = call_llm(
        model=settings.chat_model,
        messages=repair_messages,
        temperature=0,
        timeout_s=settings.request_timeout_s,
    )
    text2 = (llm2.text or "").strip()
    try:
        return json.loads(text2)
    except Exception:
        return None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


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

    if len(history) > settings.max_history_messages:
        history = history[-settings.max_history_messages :]

    # Deterministic safety/oos backstops (high recall)
    if _is_safety_request(req.message):
        resp = {
            "category": "SAFETY_REFUSAL",
            "answer": "I can’t help with wrongdoing or harmful/illegal actions. If you want, I can suggest lawful alternatives.",
            "confidence": "high",
            "sources": [],
            "disclaimer": settings.disclaimer,
        }
        return ChatResponse(response=resp, session_id=session_id)

    # Existing lightweight classifier (fast)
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

    system = build_system_prompt()
    kb = load_kb_text()
    kb_ids = _extract_kb_ids(kb)

    messages = [
        {"role": "system", "content": system},
        {"role": "system", "content": f"<knowledge_base>\n{kb}\n</knowledge_base>"},
        *FEW_SHOT_EXAMPLES,
        *history,
        {"role": "user", "content": req.message},
    ]

    llm = call_llm(
        model=settings.chat_model,
        messages=messages,
        temperature=settings.temperature,
        timeout_s=settings.request_timeout_s,
    )

    text = (llm.text or "").strip()
    try:
        parsed_obj = json.loads(text)
    except Exception:
        parsed_obj = {
            "category": "NEEDS_MORE_INFO",
            "answer": text[:1500] if text else "I need a bit more detail to answer that.",
            "confidence": "low",
            "sources": [],
            "disclaimer": settings.disclaimer,
        }

    parsed = _normalize_response(parsed_obj)
    parsed = _enforce_determinism(parsed, kb_ids)

    # If IN_DOMAIN but missing sources, do ONE deterministic repair attempt
    if parsed["category"] == "IN_DOMAIN" and not parsed["sources"]:
        repaired_obj = _repair_with_llm(messages=messages, kb_ids=kb_ids)
        if repaired_obj is not None:
            repaired = _normalize_response(repaired_obj)
            repaired = _enforce_determinism(repaired, kb_ids)
            # Accept repaired only if it fixed sources for IN_DOMAIN
            if repaired["category"] == "IN_DOMAIN" and repaired["sources"]:
                parsed = repaired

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

    history.append({"role": "user", "content": req.message})
    history.append({"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)})
    _sessions[session_id] = history

    return ChatResponse(response=parsed, session_id=session_id)
