"""LLM provider configuration — single place to swap between OpenRouter and Ollama."""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter")
LLM_MODEL = os.getenv("LLM_MODEL", "google/gemini-2.0-flash-001")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")


def get_llm() -> ChatOpenAI:
    """Return a LangChain ChatOpenAI configured for the active provider."""
    if LLM_PROVIDER == "ollama":
        return ChatOpenAI(
            model=LLM_MODEL,
            base_url=f"{OLLAMA_BASE_URL}/v1",
            api_key="ollama",  # Ollama doesn't need a real key
            temperature=0.4,
        )

    # OpenRouter (default)
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
        temperature=0.4,
    )
