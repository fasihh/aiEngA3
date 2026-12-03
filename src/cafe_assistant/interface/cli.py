"""Command-line entry points."""

import argparse
import asyncio
import sys

from cafe_assistant.application.agent.react import ReActAgent
from cafe_assistant.application.chat import ChatAssistant
from cafe_assistant.config import load_settings
from cafe_assistant.infrastructure.llm.openai_compatible import OpenAICompatibleClient
from cafe_assistant.infrastructure.mcp.gateway import McpToolGateway
from cafe_assistant.interface.container import build_knowledge
from cafe_assistant.interface.trace import format_step


def index(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Index the documents into ChromaDB")
    parser.add_argument("--chunking", choices=["whole", "paragraph"], help="override CAFE_CHUNKING")
    args = parser.parse_args(argv)
    report = build_knowledge(load_settings(), chunking=args.chunking).indexer.run()
    print(f"Indexed {report.documents} documents into {report.chunks} chunks")


def search(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Semantic search against the index")
    parser.add_argument("query")
    parser.add_argument("-k", "--top-k", type=int, default=None)
    parser.add_argument("--source", default=None, help="restrict to one document")
    args = parser.parse_args(argv)
    knowledge = build_knowledge(load_settings())
    for rank, hit in enumerate(knowledge.service.search(args.query, args.top_k, args.source), 1):
        section = hit.chunk.metadata.get("section", "")
        print(f"#{rank} dist={hit.distance:.3f} {hit.chunk.id} [{section}]")
        print("   " + hit.chunk.text.replace("\n", "\n   "))


def chat(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Chat with the knowledge assistant (one tool call)"
    )
    parser.add_argument("--ask", help="ask one question and exit")
    parser.add_argument("--no-guard", action="store_true", help="use the plain, ungrounded prompt")
    args = parser.parse_args(argv)
    asyncio.run(_chat(args.ask, grounded=not args.no_guard))


async def _chat(question: str | None, *, grounded: bool) -> None:
    settings = load_settings()
    llm = OpenAICompatibleClient.from_settings(settings)
    async with McpToolGateway() as gateway:
        assistant = ChatAssistant(llm, gateway, settings.assistant_description, grounded=grounded)
        while True:
            q = question or input("\nyou> ").strip()
            if not q:
                break
            turn = await assistant.ask(q)
            if turn.tool_call:
                print(f"  [tool] {turn.tool_call.name}({turn.tool_call.arguments})")
            print(f"bot> {turn.answer}")
            if question:
                break


def agent(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ask the iterative ReAct agent")
    parser.add_argument("--ask", help="ask one question and exit")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args(argv)
    asyncio.run(_agent(args.ask, args.max_steps))


async def _agent(question: str | None, max_steps: int | None) -> None:
    settings = load_settings()
    llm = OpenAICompatibleClient.from_settings(settings)
    async with McpToolGateway() as gateway:
        react = ReActAgent(
            llm,
            gateway,
            settings.assistant_description,
            max_steps=max_steps or settings.max_agent_steps,
            on_step=lambda step: print(format_step(step)),
        )
        while True:
            q = question or input("\nyou> ").strip()
            if not q:
                break
            result = await react.run(q)
            print(f"\n=== FINAL ANSWER ({result.stop_reason}, {result.tool_calls} tool calls) ===")
            print(result.answer)
            if question:
                break


if __name__ == "__main__":
    {"index": index, "search": search, "chat": chat, "agent": agent}[sys.argv[1]](sys.argv[2:])
