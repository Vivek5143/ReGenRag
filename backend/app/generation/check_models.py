"""Check configured model catalogs without submitting prompts or loading embeddings."""

from __future__ import annotations

import httpx

from app.core.exceptions import LLMConfigError
from app.generation import llm


def main() -> int:
    """Return nonzero when a requested model isn't listed for this account."""
    try:
        client = llm.get_llm_client()
    except LLMConfigError as exc:
        print(f"Configuration error: {exc}")
        return 1

    clients = [client]
    if isinstance(client, llm._FallbackClient):
        clients = [client.primary, client.fallback]
    ok = True
    for provider in clients:
        try:
            if isinstance(provider, llm.GeminiClient):
                response = httpx.get(
                    f"{provider.base_url}/models/{provider.model}",
                    headers={"x-goog-api-key": provider.api_key}, timeout=15.0,
                )
                response.raise_for_status()
                available = "generateContent" in response.json()["supportedGenerationMethods"]
                print(f"gemini {'available' if available else 'unavailable'}: {provider.model}")
                ok &= available
            elif isinstance(provider, llm.OpenAICompatibleClient) and provider.provider == "groq":
                response = httpx.get(
                    f"{provider.base_url}/models",
                    headers={"Authorization": f"Bearer {provider.api_key}"}, timeout=15.0,
                )
                response.raise_for_status()
                active = {row["id"] for row in response.json()["data"] if row.get("active", True)}
                for model in sorted(set(llm.configured_models().values())):
                    available = model in active
                    print(f"groq {'available' if available else 'unavailable'}: {model}")
                    ok &= available
            else:
                print("Model checks support Groq and Gemini.")
                return 1
        except httpx.HTTPStatusError as exc:
            print(f"Model check failed (HTTP {exc.response.status_code}). Check access and model ID.")
            ok = False
        except (httpx.HTTPError, ValueError, KeyError, AttributeError, TypeError) as exc:
            print(f"Model check failed ({type(exc).__name__}).")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
