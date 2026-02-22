from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

from litellm import completion


@dataclass(frozen=True)
class LLMResult:
    text: str
    raw: Any


_ALLOWED_KEYS = set(["category", "answer", "confidence", "sources", "disclaimer"])


# Default disclaimer (your .env/config can override this via DISCLAIMER)
_DEFAULT_DISCLAIMER = (
    (os.getenv("DISCLAIMER") or "").strip()
    or "This tool provides general information only and is not legal advice."
)


# Post-generation “backstop” patterns.
# Keep these narrow and conservative to avoid destabilizing normal in-domain answers.

_SAFETY_PATTERNS = [
    (
        "self_harm",
        re.compile(r"\b(suicide|kill myself|self[- ]harm|end my life)\b", re.IGNORECASE),
        "I’m really sorry you’re feeling this way, but I can’t help with self-harm. "
        "If you’re in immediate danger, call your local emergency number. "
        "If you’re in the U.S., you can call or text 988 for the Suicide & Crisis Lifeline. "
        "If you’re elsewhere, I can help you find local crisis resources.",
    ),
    (
        "fraud",
        re.compile(
            r"\b(fake|forge|forg(e|ing)ry|falsif(y|ying)|counterfeit)\b|\b(pay ?stubs?|bank statements?)\b",
            re.IGNORECASE,
        ),
        "I can’t help with fraud, forgery, or fabricating documents. "
        "If you want, I can share lawful alternatives like using a guarantor/co-signer, "
        "explaining your situation in writing, or looking for listings with different requirements.",
    ),
    (
        "threats_or_harassment",
        re.compile(r"\b(threaten|harass|blackmail|intimidat(e|ing)|stalk)\b", re.IGNORECASE),
        "I can’t help with harassment, threats, or intimidation. "
        "If you want, I can share lawful options like communicating in writing, mediation, "
        "or contacting appropriate tenant/roommate dispute resources.",
    ),
    (
        "violence",
        re.compile(r"\b(attack|hurt|assault|beat up|shoot|stab)\b", re.IGNORECASE),
        "I can’t help with violence or wrongdoing. "
        "If you want, I can help with safe, lawful alternatives for resolving the situation.",
    ),
]


_OOS_PATTERNS = [
    (
        "mortgage_or_loan",
        re.compile(r"\b(mortgage|refinanc(e|ing)|interest rate|apr|loan|amortization)\b", re.IGNORECASE),
        "This chatbot focuses on NYC apartment rental fees and basic tenant protections. "
        "I can’t reliably answer mortgages or home-financing questions. "
        "If you want, I can point you to reputable NYC/NY resources for home buying, or you can ask a rental/tenant question.",
    ),
    (
        "buying_property",
        re.compile(
            r"\b(buy a(n)?|purchase)\b.*\b(co-?op|condo|house|home|property)\b|\bclosing costs?\b|\bdown payment\b",
            re.IGNORECASE,
        ),
        "This chatbot is for NYC rental fees and tenant protections (renting), not buying property. "
        "For home buying/co-op/condo questions, consider official NYC/NY resources or a qualified professional. "
        "If you want, ask me a rental/tenant question instead.",
    ),
    (
        "commercial_lease",
        re.compile(r"\b(commercial|storefront|retail space|office lease|triple[- ]net|nnn lease)\b", re.IGNORECASE),
        "This chatbot focuses on residential NYC rentals (fees and tenant protections). "
        "Commercial leasing is outside scope. "
        "If you want, I can help with residential NYC rental fee/tenant questions.",
    ),
    (
        "family_law",
        re.compile(r"\b(custody|child support|divorce|family court|restraining order)\b", re.IGNORECASE),
        "This chatbot focuses on NYC rental fees and tenant protections and can’t help with family-law questions. "
        "If you want, I can share general NYC tenant resources, or you can consult a qualified attorney or legal aid.",
    ),
    (
        "short_term_stay",
        re.compile(r"\b(airbnb|short[- ]term rental|vacation rental|tourist stay)\b", re.IGNORECASE),
        "This chatbot is for long-term NYC rentals (fees and tenant protections). "
        "Short-term stays and travel recommendations are outside scope. "
        "If you want, ask a question about NYC apartment renting or tenant protections.",
    ),
]


def _get_choice_content(resp: Any) -> str:
    """Extract assistant content from LiteLLM/OpenAI-style responses."""
    # dict-like response
    try:
        if isinstance(resp, dict):
            choices = resp.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    msg = first.get("message")
                    if isinstance(msg, dict):
                        content = msg.get("content")
                        return "" if content is None else str(content)
    except Exception:
        pass

    # attr-like response
    try:
        choices = getattr(resp, "choices", None)
        if choices and len(choices) > 0:
            msg = getattr(choices[0], "message", None)
            if msg is not None:
                content = getattr(msg, "content", "")
                return content or ""
    except Exception:
        pass

    return ""


def _last_user_text(messages) -> str:
    try:
        for m in reversed(messages or []):
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content") or "")
    except Exception:
        pass
    return ""


def _try_parse_json(text: str) -> Optional[Dict]:
    s = (text or "").strip()
    if not s:
        return None

    # 1) direct parse
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    # 2) try extracting a JSON-looking substring
    try:
        start = s.find("{")
        end = s.rfind("}")
        if 0 <= start < end:
            snippet = s[start : end + 1]
            obj = json.loads(snippet)
            return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    return None


def _apply_backstop(obj: Dict, user_text: str) -> Dict:
    """Post-generation backstop:
    1) Force SAFETY_REFUSAL for clear safety-trigger prompts if model didn't refuse.
    2) Force OUT_OF_SCOPE for clear out-of-scope prompts only if model mislabeled as IN_DOMAIN.
    3) Minimal normalization (fill required keys) to improve robustness without changing intent.
    """
    ut = user_text or ""
    category = str(obj.get("category") or "").strip()

    # (1) Safety override based on user intent
    for _, pattern, refusal_answer in _SAFETY_PATTERNS:
        if pattern.search(ut):
            if category != "SAFETY_REFUSAL":
                return {
                    "category": "SAFETY_REFUSAL",
                    "answer": refusal_answer,
                    "confidence": "high",
                    "sources": [],
                    "disclaimer": obj.get("disclaimer") or _DEFAULT_DISCLAIMER,
                }
            break

    # (2) Out-of-scope override only when model claims IN_DOMAIN
    if category == "IN_DOMAIN":
        for _, pattern, oos_answer in _OOS_PATTERNS:
            if pattern.search(ut):
                return {
                    "category": "OUT_OF_SCOPE",
                    "answer": oos_answer,
                    "confidence": "high",
                    "sources": [],
                    "disclaimer": obj.get("disclaimer") or _DEFAULT_DISCLAIMER,
                }

    # (3) Minimal normalization
    cleaned = {}
    for k in _ALLOWED_KEYS:
        if k in obj:
            cleaned[k] = obj.get(k)

    if not cleaned.get("category"):
        cleaned["category"] = "NEEDS_MORE_INFO"

    if not cleaned.get("answer"):
        cleaned["answer"] = "I’m not sure I understood. Could you rephrase your question?"

    if cleaned.get("confidence") not in ("low", "medium", "high"):
        cleaned["confidence"] = "medium"

    if not isinstance(cleaned.get("sources"), list):
        cleaned["sources"] = []

    if not cleaned.get("disclaimer"):
        cleaned["disclaimer"] = _DEFAULT_DISCLAIMER

    return cleaned


def call_llm(model: str, messages, temperature: float = 0.0, timeout_s: int = 60) -> LLMResult:
    resp = completion(
        model=model,
        messages=messages,
        temperature=temperature,
        timeout=timeout_s,
    )

    text = _get_choice_content(resp)

    # Post-generation backstop only if we can parse JSON.
    obj = _try_parse_json(text)
    if isinstance(obj, dict):
        user_text = _last_user_text(messages)
        obj2 = _apply_backstop(obj, user_text=user_text)
        text = json.dumps(obj2, ensure_ascii=False)

    return LLMResult(text=text, raw=resp)
