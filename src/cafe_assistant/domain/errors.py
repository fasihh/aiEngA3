class AssistantError(Exception):
    """Base class for all application errors."""


class UnknownToolError(AssistantError):
    def __init__(self, name: str, available: list[str]) -> None:
        super().__init__(f"Unknown tool {name!r}. Available tools: {', '.join(available)}")
        self.name = name


class InvalidToolArgumentsError(AssistantError):
    """Arguments did not match the tool's input schema."""


class ToolExecutionError(AssistantError):
    """The tool ran but failed."""


class LLMResponseError(AssistantError):
    """The LLM output could not be interpreted as a decision (or the API rejected it)."""


class LLMRequestError(AssistantError):
    """The LLM call itself failed (auth, rate limit, network)."""


class DocumentNotFoundError(AssistantError):
    pass
