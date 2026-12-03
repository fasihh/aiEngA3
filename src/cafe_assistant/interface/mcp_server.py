import os

os.environ.setdefault("TQDM_DISABLE", "1")

from cafe_assistant.config import load_settings  # noqa: E402
from cafe_assistant.infrastructure.mcp.server import create_server  # noqa: E402
from cafe_assistant.interface.container import build_knowledge  # noqa: E402


def main() -> None:
    settings = load_settings()
    knowledge = build_knowledge(settings)
    instructions = (
        f"This server gives access to the documents of {settings.assistant_description}. "
        "Answer only from what the tools return."
    )
    create_server(knowledge.service, instructions).run()


if __name__ == "__main__":
    main()
