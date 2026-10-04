#local model interface. we can swap the provider without rewriting the routing system
import requests
from app.config import settings


class OllamaClient:

    def __init__(self):

        self.base_url = settings.ollama_url.rstrip("/")


    def health(self) -> bool:

        try:

            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=3,
            )

            return response.ok

        except requests.RequestException:

            return False


    def embed(self, text: str) -> list[float]:

        response = requests.post(

            f"{self.base_url}/api/embed",

            json={
                "model": settings.embedding_model,
                "input": text,
            },

            timeout=120,
        )

        response.raise_for_status()

        data = response.json()

        embeddings = data.get("embeddings", [])

        if not embeddings:

            raise RuntimeError(
                "Ollama returned no embedding"
            )

        return embeddings[0]


    def generate(
        self,
        prompt: str,
        model: str,
        max_tokens: int,
    ) -> dict:

        response = requests.post(

            f"{self.base_url}/api/generate",

            json={

                "model": model,

                "prompt": prompt,

                "stream": False,

                "options": {

                    "num_predict": max_tokens,

                    "temperature": 0,
                },
            },

            timeout=600,
        )

        response.raise_for_status()

        data = response.json()

        return {

            "answer": (
                data.get("response") or ""
            ).strip(),

            "input_tokens": int(
                data.get("prompt_eval_count") or 0
            ),

            "output_tokens": int(
                data.get("eval_count") or 0
            ),
        }


ollama = OllamaClient()