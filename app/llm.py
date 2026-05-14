import os
import ollama

# -----------------------------------------------------------------------------
# Model selection (hackathon-friendly)
# -----------------------------------------------------------------------------
# LLM_PROVIDER: "ollama" (default) | "claude" | "openai"
# OLLAMA_MODEL:  e.g. llama3 (must be pulled in local Ollama)
# -----------------------------------------------------------------------------
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or "ollama").strip().lower()
OLLAMA_MODEL = (os.getenv("OLLAMA_MODEL") or "llama3").strip()


def _ask_ollama(prompt: str) -> str:
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a precise RCA assistant. Keep answers short, factual, and to the point.",
            },
            {"role": "user", "content": prompt},
        ],
        options={
            "num_predict": 80,
            "temperature": 0.2,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
        },
    )
    return response["message"]["content"]


def _ask_claude_placeholder(_prompt: str) -> str:
    """
    --- Claude (Anthropic) — not implemented in this prototype ---
    When ready:
      pip install anthropic
      export ANTHROPIC_API_KEY=...
      export LLM_PROVIDER=claude

    Example sketch (do not enable until keys/SDK are in place):
      import anthropic
      client = anthropic.Anthropic()
      msg = client.messages.create(
          model="claude-sonnet-4-20250514",
          max_tokens=512,
          messages=[{"role": "user", "content": _prompt}],
      )
      return msg.content[0].text
    """
    return (
        "[LLM_PROVIDER=claude] Stub only. "
        "Wire Anthropic SDK + ANTHROPIC_API_KEY, or set LLM_PROVIDER=ollama for local Llama."
    )


def _ask_openai_placeholder(_prompt: str) -> str:
    """
    --- OpenAI — not implemented in this prototype ---
    When ready:
      pip install openai
      export OPENAI_API_KEY=...
      export LLM_PROVIDER=openai

    Example sketch:
      from openai import OpenAI
      client = OpenAI()
      r = client.chat.completions.create(
          model="gpt-4o-mini",
          messages=[{"role": "user", "content": _prompt}],
      )
      return r.choices[0].message.content or ""
    """
    return (
        "[LLM_PROVIDER=openai] Stub only. "
        "Wire OpenAI SDK + OPENAI_API_KEY, or set LLM_PROVIDER=ollama for local Llama."
    )


def ask_llm(prompt: str) -> str:
    """Dispatch to the configured LLM backend."""
    if LLM_PROVIDER == "ollama":
        return _ask_ollama(prompt)
    if LLM_PROVIDER == "claude":
        return _ask_claude_placeholder(prompt)
    if LLM_PROVIDER == "openai":
        return _ask_openai_placeholder(prompt)
    return (
        f"[LLM_PROVIDER={LLM_PROVIDER!r}] Unknown provider. "
        "Use ollama, claude, or openai."
    )


def stream_llm(prompt: str):
    """Streaming path stays on Ollama for local demos."""
    stream = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a strict RCA extraction engine. Be concise.",
            },
            {"role": "user", "content": prompt},
        ],
        stream=True,
        options={
            "num_predict": 80,
            "temperature": 0.2,
            "top_p": 0.9,
        },
    )

    for chunk in stream:
        if "message" in chunk and "content" in chunk["message"]:
            yield chunk["message"]["content"]
