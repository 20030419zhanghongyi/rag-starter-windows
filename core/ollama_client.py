import os

import requests


class OllamaClient:
    """Simple Ollama client for optional answer generation."""

    def __init__(self, model_name: str = None, base_url: str = None):
        self.url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/api/generate")
        self.model_name = model_name or os.getenv("OLLAMA_MODEL", "deepseek-r1:7b")

    def chat_with_rag(self, prompt: str, context: str) -> str:
        full_prompt = (
            "You are a helpful assistant. Use the provided context to answer. "
            "If context is insufficient, say you do not know.\n\n"
            f"[Context]\n{context}\n\n"
            f"[Question]\n{prompt}\n\n"
            "[Answer]"
        )

        payload = {
            "model": self.model_name,
            "prompt": full_prompt,
            "stream": False,
        }

        try:
            response = requests.post(self.url, json=payload, timeout=60)
            response.raise_for_status()
            return response.json().get("response", "")
        except requests.exceptions.ConnectionError:
            return "Unable to connect to Ollama. Start Ollama and ensure model is available."
        except Exception as e:
            return f"Ollama request failed: {e}"


if __name__ == "__main__":
    client = OllamaClient()
    answer = client.chat_with_rag("What is this project?", "This is a local RAG demo.")
    print(answer)
