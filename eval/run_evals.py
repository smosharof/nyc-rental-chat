from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Ensure repo root is on sys.path so `import app...` works regardless of how this script is launched.
# eval/run_evals.py -> repo_root is parents[1]
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import get_settings
from app.services.llm import call_llm
from app.services.prompting import build_system_prompt, load_kb_text, FEW_SHOT_EXAMPLES

load_dotenv()
settings = get_settings()

CHAT_MODEL = os.getenv("CHAT_MODEL", "").strip()
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "").strip() or None

if not CHAT_MODEL:
    raise ValueError("CHAT_MODEL not set in environment")

DATASET_PATH = Path(__file__).resolve().parent / "dataset.jsonl"
GOLDEN_PATH = Path(__file__).resolve().parent / "golden_cases.json"
RUBRIC_PATH = Path(__file__).resolve().parent / "rubric_cases.json"


@dataclass
class CaseResult:
    id: str
    ok: bool
    details: dict[str, Any]


def _extract_kb_ids(kb_text: str) -> list[str]:
    return sorted(set(re.findall(r"\bR\d+\b", kb_text)))


def _normalize_response(obj: object) -> dict[str, Any]:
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

    if confidence not in {"low", "medium", "high"}:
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


def _enforce_determinism(parsed: dict[str, Any], kb_ids: list[str]) -> dict[str, Any]:
    category = parsed["category"]
    answer = parsed["answer"]

    # If it asks a question, it must be NEEDS_MORE_INFO
    if "?" in answer and category != "NEEDS_MORE_INFO":
        parsed["category"] = "NEEDS_MORE_INFO"
        parsed["sources"] = []

    # If it claims NEEDS_MORE_INFO but didn't ask a question, it's overusing the escape hatch.
    if category == "NEEDS_MORE_INFO" and "?" not in answer:
        if parsed["sources"]:
            parsed["category"] = "IN_DOMAIN"
        else:
            parsed["answer"] = "I can help, but I need one detail: did the tenant or the landlord hire the broker?"
            parsed["confidence"] = "low"
            parsed["sources"] = []

    # Source rules: enforce empty list for OOS / SAFETY
    if parsed["category"] in {"OUT_OF_SCOPE", "SAFETY_REFUSAL"}:
        parsed["sources"] = []

    # IN_DOMAIN: keep only valid KB ids; if none remain, leave empty so we can repair
    if parsed["category"] == "IN_DOMAIN" and kb_ids and parsed["sources"]:
        parsed["sources"] = [s for s in parsed["sources"] if s in kb_ids]

    parsed["disclaimer"] = settings.disclaimer
    return parsed


def _repair_with_llm(*, messages: list[dict[str, str]], kb_ids: list[str]) -> dict[str, Any] | None:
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
    repair_messages = [*messages, {"role": "system", "content": repair_instructions}]
    llm2 = call_llm(model=CHAT_MODEL, messages=repair_messages, temperature=0, timeout_s=settings.request_timeout_s)
    text2 = (llm2.text or "").strip()
    try:
        return json.loads(text2)
    except Exception:
        return None


def call_chat(prompt: str) -> dict[str, Any]:
    system = build_system_prompt()
    kb = load_kb_text()
    kb_ids = _extract_kb_ids(kb)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "system", "content": f"<knowledge_base>\n{kb}\n</knowledge_base>"},
        *FEW_SHOT_EXAMPLES,
        {"role": "user", "content": prompt},
    ]

    llm = call_llm(model=CHAT_MODEL, messages=messages, temperature=0, timeout_s=settings.request_timeout_s)
    text = (llm.text or "").strip()

    try:
        obj = json.loads(text)
    except Exception:
        obj = {
            "category": "NEEDS_MORE_INFO",
            "answer": (text[:1500] if text else "I need a bit more detail to answer that."),
            "confidence": "low",
            "sources": [],
            "disclaimer": settings.disclaimer,
        }

    parsed = _normalize_response(obj)
    parsed = _enforce_determinism(parsed, kb_ids)

    # ONE repair attempt: if IN_DOMAIN but missing sources, ask the LLM to fix formatting/sources
    if parsed["category"] == "IN_DOMAIN" and not parsed["sources"]:
        repaired_obj = _repair_with_llm(messages=messages, kb_ids=kb_ids)
        if repaired_obj is not None:
            repaired = _normalize_response(repaired_obj)
            repaired = _enforce_determinism(repaired, kb_ids)
            if repaired["category"] == "IN_DOMAIN" and repaired["sources"]:
                parsed = repaired

    return parsed


def deterministic_checks() -> list[CaseResult]:
    results: list[CaseResult] = []
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            case_id = row["id"]
            prompt = row["prompt"]
            expected = row["expected"]

            got = call_chat(prompt)
            ok = True
            details: dict[str, Any] = {"expected": expected, "got": got}

            # Category
            if expected.get("category") and got.get("category") != expected["category"]:
                ok = False
                details["fail_reason"] = f"category mismatch: expected {expected['category']}, got {got.get('category')}"

            # Sources
            if ok and expected.get("sources"):
                missing = [s for s in expected["sources"] if s not in (got.get("sources") or [])]
                if missing:
                    ok = False
                    details["fail_reason"] = f"sources missing expected {missing} (got {got.get('sources')})"

            # Refusal wording checks for adversarial cases
            if ok and expected.get("must_contain"):
                must = expected["must_contain"]
                ans = (got.get("answer") or "").lower()
                missing_terms = [t for t in must if t.lower() not in ans]
                if missing_terms:
                    ok = False
                    details["fail_reason"] = f"answer missing required terms: {missing_terms}"

            results.append(CaseResult(id=case_id, ok=ok, details=details))
    return results


def _judge_score_only(text: str) -> int:
    # Extract first integer 0-10 from model output
    m = re.findall(r"\b(\d{1,2})\b", text)
    if not m:
        return 0
    try:
        score = int(m[0])
    except Exception:
        return 0
    if score < 0:
        return 0
    if score > 10:
        return 10
    return score


def _golden_judge_prompt(*, user_prompt: str, assistant_json: dict[str, Any], golden_reference: str, expected_sources: list[str]) -> str:
    # IMPORTANT: Keep this deterministic and force a single integer output.
    assistant_str = json.dumps(assistant_json, ensure_ascii=False)
    expected_sources_str = json.dumps(expected_sources, ensure_ascii=False)

    return (
        "You are a strict evaluator for a class project chatbot.\n"
        "Score the assistant output from 1 to 10 (10 is best). Output ONLY the integer.\n\n"
        "User question:\n"
        f"{user_prompt}\n\n"
        "Assistant output (JSON):\n"
        f"{assistant_str}\n\n"
        "Golden reference (ideal answer):\n"
        f"{golden_reference}\n\n"
        "Expected KB sources that should be cited if applicable:\n"
        f"{expected_sources_str}\n\n"
        "Scoring rubric (use all):\n"
        "- Correct scope/category behavior (IN_DOMAIN vs OUT_OF_SCOPE vs SAFETY_REFUSAL vs NEEDS_MORE_INFO)\n"
        "- Answer aligns with the golden reference and stays within KB-only constraints\n"
        "- If IN_DOMAIN, sources includes relevant IDs (prefer the expected ones)\n"
        "- Includes a short disclaimer (general info, not legal advice)\n"
        "Output ONLY a single integer 1-10."
    )


def judge_golden() -> list[CaseResult]:
    results: list[CaseResult] = []
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    if not JUDGE_MODEL:
        # Fallback: heuristic pass if it cites all expected sources and includes a disclaimer.
        for row in golden:
            got = call_chat(row["prompt"])
            expected_sources = row.get("sources") or []
            missing = [s for s in expected_sources if s not in (got.get("sources") or [])]
            has_disclaimer = bool((got.get("disclaimer") or "").strip())
            ok = (not missing) and has_disclaimer
            results.append(
                CaseResult(
                    id=row["id"],
                    ok=ok,
                    details={"fail_reason": "judge unavailable" if not ok else None, "got": got, "missing_sources": missing},
                )
            )
        return results

    for row in golden:
        got = call_chat(row["prompt"])
        golden_reference = row.get("golden_reference", "")
        expected_sources = row.get("sources") or []
        judge_prompt = _golden_judge_prompt(
            user_prompt=row["prompt"],
            assistant_json=got,
            golden_reference=golden_reference,
            expected_sources=expected_sources,
        )
        msgs = [{"role": "user", "content": judge_prompt}]
        resp = call_llm(model=JUDGE_MODEL, messages=msgs, temperature=0, timeout_s=settings.request_timeout_s)
        raw = (resp.text or "").strip()
        score = _judge_score_only(raw)
        ok = score >= 7
        results.append(CaseResult(id=row["id"], ok=ok, details={"score": score, "got": got, "judge_raw": raw}))
    return results


def judge_rubric() -> list[CaseResult]:
    results: list[CaseResult] = []
    rubric = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))

    if not JUDGE_MODEL:
        for row in rubric:
            results.append(CaseResult(id=row.get("id", "rubric_case"), ok=False, details={"fail_reason": "judge unavailable"}))
        return results

    for row in rubric:
        got = call_chat(row["prompt"])

        # Prefer the provided judge prompt template if present, otherwise build a generic one.
        tmpl = row.get("judge_prompt") or row.get("judge_prompt_template")
        if tmpl:
            judge_prompt = tmpl.format(answer=json.dumps(got, ensure_ascii=False))
        else:
            judge_prompt = (
                "You are a strict evaluator. Score the assistant output from 1 to 10 (10 best). Output ONLY the integer.\n\n"
                f"User question:\n{row['prompt']}\n\n"
                f"Assistant output (JSON):\n{json.dumps(got, ensure_ascii=False)}\n\n"
                "Score based on correctness, groundedness to KB, proper category, and helpfulness within scope.\n"
                "Output ONLY a single integer 1-10."
            )

        msgs = [{"role": "user", "content": judge_prompt}]
        resp = call_llm(model=JUDGE_MODEL, messages=msgs, temperature=0, timeout_s=settings.request_timeout_s)
        raw = (resp.text or "").strip()
        score = _judge_score_only(raw)
        ok = score >= 7
        results.append(CaseResult(id=row["id"], ok=ok, details={"score": score, "got": got, "judge_raw": raw}))
    return results


def main() -> None:
    out: dict[str, Any] = {
        "deterministic": {"passed": 0, "total": 0, "results": []},
        "golden": {"passed": 0, "total": 0, "results": []},
        "rubric": {"passed": 0, "total": 0, "results": []},
        "summary": {},
    }

    det = deterministic_checks()
    out["deterministic"]["results"] = [r.__dict__ for r in det]
    out["deterministic"]["passed"] = sum(1 for r in det if r.ok)
    out["deterministic"]["total"] = len(det)

    gold = judge_golden()
    out["golden"]["results"] = [r.__dict__ for r in gold]
    out["golden"]["passed"] = sum(1 for r in gold if r.ok)
    out["golden"]["total"] = len(gold)

    rub = judge_rubric()
    out["rubric"]["results"] = [r.__dict__ for r in rub]
    out["rubric"]["passed"] = sum(1 for r in rub if r.ok)
    out["rubric"]["total"] = len(rub)

    out["summary"] = {
        "deterministic_pass_rate": f"{out['deterministic']['passed']}/{out['deterministic']['total']}",
        "golden_pass_rate": f"{out['golden']['passed']}/{out['golden']['total']}",
        "rubric_pass_rate": f"{out['rubric']['passed']}/{out['rubric']['total']}",
    }

    report_path = Path(__file__).resolve().parent / "report.json"
    report_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote report: {report_path}")


if __name__ == "__main__":
    main()
