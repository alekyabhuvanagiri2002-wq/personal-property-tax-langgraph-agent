"""
LLM configuration helper compatible with both Streamlit Cloud (st.secrets)
and local .env development.
"""

import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)

GROQ_MODEL = "openai/gpt-oss-120b"
DEEPSEEK_MODEL = "deepseek-chat"


def _get_secret(key: str) -> str:
    """Read a secret from Streamlit st.secrets first, then environment variables."""
    try:
        import streamlit as st
        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(key, "").strip()


def detect_available_providers() -> list[str]:
    """Return list of configured providers."""
    providers = []
    if _get_secret("GROQ_API_KEY"):
        providers.append("Groq")
    if _get_secret("DEEPSEEK_API_KEY"):
        providers.append("DeepSeek")
    return providers


def get_llm(
    provider_override: str | None = None,
    api_key_override: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 600,
):
    """Instantiate ChatGroq or ChatDeepSeek cleanly."""
    provider = provider_override
    if not provider or provider == "Auto":
        avail = detect_available_providers()
        provider = avail[0] if avail else "none"

    if provider == "Groq":
        from langchain_groq import ChatGroq
        key = (api_key_override or "").strip() or _get_secret("GROQ_API_KEY")
        if not key:
            raise ValueError("Missing GROQ_API_KEY in secrets or environment.")
        return ChatGroq(
            model=GROQ_MODEL,
            api_key=key,
            temperature=temperature,
            max_tokens=max_tokens + 700,
            reasoning_effort="low",
            max_retries=4,
        )

    if provider == "DeepSeek":
        from langchain_deepseek import ChatDeepSeek
        key = (api_key_override or "").strip() or _get_secret("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError("Missing DEEPSEEK_API_KEY in secrets or environment.")
        return ChatDeepSeek(
            model=DEEPSEEK_MODEL,
            api_key=key,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=4,
        )

    raise ValueError("No API key found. Configure GROQ_API_KEY or DEEPSEEK_API_KEY in Streamlit secrets or .env.")
