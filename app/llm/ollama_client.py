from langchain_ollama import ChatOllama


class IncompleteGenerationError(RuntimeError):
    """Raised when Ollama terminates generation early due to output token limit."""


class OllamaClient:
    def __init__(
        self,
        model: str = "llama3.2:3b",
        temperature: float = 0.0,
        response_format: str | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        timeout: float | None = None,
    ):
        self.model = model
        self.temperature = temperature
        self.response_format = response_format
        self.num_predict = num_predict
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.last_response_metadata: dict = {}

        options: dict = {
            "model": model,
            "temperature": temperature,
        }

        if response_format is not None:
            options["format"] = response_format
        if num_predict is not None:
            options["num_predict"] = num_predict
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        if timeout is not None:
            options["client_kwargs"] = {"timeout": timeout}

        self.llm = ChatOllama(**options)

    def get_chat_model(self):
        """Return the underlying LangChain chat model."""
        return self.llm

    def invoke(self, prompt: str) -> str:
        response = self.llm.invoke(prompt)
        metadata = getattr(response, "response_metadata", None)
        self.last_response_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        if (
            self.num_predict is not None
            and self.last_response_metadata.get("done_reason") == "length"
        ):
            raise IncompleteGenerationError(
                f"Ollama generation for model={self.model!r} stopped at num_predict={self.num_predict} "
                f"(done_reason='length')."
            )
        return response.content
