"""
utils/llm_client.py
The only file that talks to the AI. Uses Groq (free tier).
Every module that needs the AI calls ask_llm() from here.
"""

from app_config import GROQ_API_KEY, LLM_MODEL, LLM_MAX_TOKENS

_client = None


def _get_client():
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
        from groq import Groq
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def ask_llm(prompt: str, system: str = None, max_tokens: int = None) -> str:
    """Send a prompt and return the reply text. Raises RuntimeError if the key is missing."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = _get_client().chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        max_tokens=max_tokens or LLM_MAX_TOKENS,
    )
    return response.choices[0].message.content.strip()