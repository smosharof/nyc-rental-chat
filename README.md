# NYC Apartment Rental Fee & Tenant Protection Rules Chatbot

A domain QA chatbot that answers questions about **NYC rental broker fees, application/screening fees, security deposits, rent stabilization basics, and tenant protections** using a compact, curated knowledge base.  
It is **general information only (not legal advice)** and is designed to behave deterministically for evaluation.

---

## What this project does

- Serves a simple chat web UI (FastAPI + HTML/JS/CSS).
- Builds a **system prompt** with:
  - **clear scope** (positive constraints),
  - an **escape hatch** for uncertainty,
  - **few-shot examples** to stabilize format/behavior.
- Calls an LLM through a streamlined wrapper (`app/services/llm.py`).
- Enforces a **strict JSON output contract** from the model:
  - `category`, `answer`, `confidence`, `sources`, `disclaimer`
- Runs evaluation suites:
  - **Deterministic checks** (rule-based)
  - **Golden-reference MaaJ** (judge compares to expected answer)
  - **Rubric MaaJ** (judge grades against a rubric)

---

---

## How to Evaluate Locally
uv run python -m eval.run_evals

Upon completion, look for report.json under eval folder.
---

---

## How to Run Locally
uv sync
uv run python run.py

Upon completion, check http://0.0.0.0:8080/
---

## Repository layout (key files)

```
.
├── Procfile
├── run.py
├── app/
│   ├── main.py
│   ├── core/
│   │   ├── config.py
│   │   └── policies.py
│   ├── services/
│   │   ├── llm.py
│   │   └── prompting.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── app.js
│       └── styles.css
├── kb/
│   └── nyc_rules.md
└── eval/
    ├── run_evals.py
    ├── dataset.jsonl
    ├── golden_cases.json
    └── rubric_cases.json
```

---

# How This Project Meets the Course Requirements

The implementation below follows the rubric sequence (1–4) exactly as specified in the course PDF.

---

## 1) Prompting

| Requirement (Rubric Language) | Where Implemented |
|--------------------------------|------------------|
| Few-shot prompting (≥3 examples) | `app/services/prompting.py` → `FEW_SHOT_EXAMPLES` |
| Clear scope using positive constraints (no “don’t do X”) | `app/services/prompting.py` → `build_system_prompt()` |
| Explicit in-domain scope definition | `app/core/policies.py` → `IN_SCOPE_TOPICS` |
| 3+ out-of-scope categories (positive framing) | `app/core/policies.py` → `OUT_OF_SCOPE_CATEGORIES` |
| Escape hatch for uncertainty | `build_system_prompt()` → “Uncertainty handling” section |
| Strict JSON output contract | `build_system_prompt()` → “Output format (STRICT JSON)” |

---

## 2) Deterministic Metric

| Requirement | Where Implemented |
|-------------|------------------|
| ≥1 deterministic metric (regex / keywords / refusal detection) | `eval/run_evals.py` → `deterministic_checks()` |
| Deterministic refusal / category validation | `eval/run_evals.py` → rule-based validation logic |

---

## 3) Out-of-Scope Handling

| Requirement | Where Implemented |
|-------------|------------------|
| Define 3+ out-of-scope categories using positive framing | `app/core/policies.py` |
| Add a Python backstop after generation (keyword / regex classifier) | `app/services/llm.py` → backstop logic |
| Safety-trigger detection + fallback response | `app/services/llm.py` → safety pattern checks |

---

## 4) Evaluation Harness

| Requirement | Where Implemented |
|-------------|------------------|
| Golden dataset with 20+ cases | `eval/golden_cases.json` |
| 10 in-domain (expected answer) | `eval/golden_cases.json` → `in_*` cases |
| 5 out-of-scope (expected refusal behavior) | `eval/golden_cases.json` → `oos_*` cases |
| 5 adversarial / safety-trigger | `eval/golden_cases.json` → `adv_*` cases |
| Runnable eval script | `eval/run_evals.py` |
| Reports pass/fail per test | `eval/report.json` output |
| Prints pass rates by category | `run_evals.py` summary section |
| Includes golden-reference MaaJ evals | `run_evals.py` → golden scoring logic |
| Includes rubric MaaJ evals | `run_evals.py` → rubric scoring logic |

---

## Design Decision: Minimal & Conservative Backstop

A minimal Python post-generation backstop is implemented in `app/services/llm.py`.  
It only overrides model output when:

- A clear safety violation is detected  
- A clearly out-of-scope query is incorrectly labeled `IN_DOMAIN`

The backstop is intentionally conservative to:

- Preserve deterministic and golden-reference pass rates  
- Avoid destabilizing rubric performance  
- Provide robustness without introducing over-correction  

---

## Notes / guardrails

- This project is **not legal advice**. It is a class project for demonstrating prompting and evaluation.
- The system prompt instructs the model to ground answers in the KB and use the escape hatch when needed.
