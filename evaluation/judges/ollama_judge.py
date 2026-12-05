import re
from typing import Optional

from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_ollama import ChatOllama


class LocalOllamaJudge(DeepEvalBaseLLM):
    """Sequential local Ollama judge compatible with DeepEval metrics."""

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://127.0.0.1:11434",
        temperature: float = 0.0,
        json_mode: bool = True,
    ) -> None:
        self.model_id = model
        self.base_url = base_url
        self.temperature = temperature
        self.json_mode = json_mode
        super().__init__(model=model)

    def load_model(self) -> ChatOllama:
        options = {
            "model": self.model_id,
            "base_url": self.base_url,
            "temperature": self.temperature,
        }
        if self.json_mode:
            options["format"] = "json"
        return ChatOllama(**options)

    @staticmethod
    def _clean_output(text: str) -> str:
        stripped = text.strip()
        fence = re.fullmatch(
            r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```",
            stripped,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if fence:
            return fence.group(1).strip()
        return stripped

    def generate(self, prompt: str, schema: Optional[object] = None) -> str:
        response = self.model.invoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)
        return self._clean_output(str(content))

    async def a_generate(self, prompt: str, schema: Optional[object] = None) -> str:
        return self.generate(prompt, schema=schema)

    def get_model_name(self) -> str:
        return f"ollama:{self.model_id}"

    def supports_json_mode(self) -> Optional[bool]:
        return self.json_mode

    def supports_temperature(self) -> Optional[bool]:
        return True
