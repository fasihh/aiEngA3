import asyncio
import re

from cafe_assistant.application.chat import ChatAssistant, ChatTurn
from cafe_assistant.config import load_settings
from cafe_assistant.infrastructure.llm.openai_compatible import OpenAICompatibleClient
from cafe_assistant.infrastructure.mcp.gateway import McpToolGateway

QUESTIONS = [
    "What time do you open on Saturday?",
    "Which drinks can be made without dairy?",
    "How do I get there from the station?",
    "Are dogs allowed inside?",
    "Do you take reservations?",
]
OUT_OF_SCOPE = "Do you offer home delivery, and do you have a loyalty card?"


def show(turn: ChatTurn) -> None:
    print(f"\nQ: {turn.question}")
    if turn.tool_call and turn.tool_result:
        print(f"  LLM chose tool : {turn.tool_call.name} {turn.tool_call.arguments}")
        sources = re.findall(r"source: (\S+(?: > [^(]+)?)", turn.tool_result.content)
        returned = [s.strip() for s in sources] or turn.tool_result.content[:70].replace("\n", " ")
        print(f"  tool returned  : {returned}")
    else:
        print("  LLM chose no tool")
    print(f"  ANSWER: {turn.answer}")


async def main() -> None:
    settings = load_settings()
    llm = OpenAICompatibleClient.from_settings(settings)
    async with McpToolGateway() as gateway:
        grounded = ChatAssistant(llm, gateway, settings.assistant_description)
        print("=" * 72 + "\nCafé questions (grounded prompt)\n" + "=" * 72)
        for question in QUESTIONS:
            show(await grounded.ask(question))

        print("\n" + "=" * 72 + "\nOut-of-scope question\n" + "=" * 72)
        print("\n--- plain prompt (no safeguard) ---")
        plain = ChatAssistant(llm, gateway, settings.assistant_description, grounded=False)
        show(await plain.ask(OUT_OF_SCOPE))
        print("\n--- grounded prompt (safeguard) ---")
        show(await grounded.ask(OUT_OF_SCOPE))


if __name__ == "__main__":
    asyncio.run(main())
