import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    chat_model: str
    judge_model: str
    app_env: str
    max_history_messages: int
    temperature: float
    request_timeout_s: int
    disclaimer: str
    vertexai_project: str
    vertexai_location: str


def _resolve_temperature(app_env: str, raw_temp: str) -> float:
    """
    Temperature resolution rules:

    1) If APP_ENV == "eval" → force deterministic (0.0)
    2) If TEMPERATURE is explicitly set → use it
    3) Otherwise → default to 0.6
    """
    if app_env == "eval":
        return 0.0

    if raw_temp is not None and raw_temp.strip() != "":
        try:
            return float(raw_temp)
        except ValueError:
            return 0.6

    return 0.6


def get_settings() -> Settings:
    app_env = os.getenv("APP_ENV", "dev").strip().lower()

    chat_model = os.getenv("CHAT_MODEL", "").strip()
    if not chat_model:
        raise ValueError("CHAT_MODEL not set in environment")

    judge_model = os.getenv("JUDGE_MODEL", "").strip()
    raw_temp = os.getenv("TEMPERATURE")

    temperature = _resolve_temperature(app_env, raw_temp)

    disclaimer = os.getenv(
        "DISCLAIMER",
        "This tool provides general information only and is not legal advice."
    ).strip()

    return Settings(
        chat_model=chat_model,
        judge_model=judge_model,
        app_env=app_env,
        max_history_messages=int(os.getenv("MAX_HISTORY_MESSAGES", "16")),
        temperature=temperature,
        request_timeout_s=int(os.getenv("REQUEST_TIMEOUT_S", "60")),
        disclaimer=disclaimer,
        vertexai_project=os.getenv("VERTEXAI_PROJECT", "").strip(),
        vertexai_location=os.getenv("VERTEXAI_LOCATION", "us-central1").strip(),
    )
