import asyncio

from cafe_assistant.application.agent.react import ReActAgent
from cafe_assistant.config import load_settings
from cafe_assistant.infrastructure.llm.openai_compatible import OpenAICompatibleClient
from cafe_assistant.infrastructure.mcp.gateway import McpToolGateway
from cafe_assistant.interface.trace import format_step

CHALLENGE = (
    "I'm planning to visit the café with my cat. Can I sit outside, what food options "
    "are available, and are there any allergy considerations I should know about?"
)
SIMPLE = "What time do you open on Saturday?"


async def main() -> None:
    settings = load_settings()
    llm = OpenAICompatibleClient.from_settings(settings)
    async with McpToolGateway() as gateway:
        agent = ReActAgent(
            llm,
            gateway,
            settings.assistant_description,
            max_steps=settings.max_agent_steps,
            on_step=lambda step: print(format_step(step)),
        )
        for title, question in (
            ("CASE 1: multi-call (challenge)", CHALLENGE),
            ("CASE 2: stops early (simple)", SIMPLE),
        ):
            print(f"\n{'=' * 72}\n{title}\nQ: {question}\n{'=' * 72}")
            result = await agent.run(question)
            print(f"\n=== FINAL ANSWER [{result.stop_reason}, {result.tool_calls} tool calls] ===")
            print(result.answer)


if __name__ == "__main__":
    asyncio.run(main())
