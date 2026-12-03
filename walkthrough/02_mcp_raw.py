import json
import subprocess
import sys

PROTOCOL_VERSION = "2025-06-18"
MAX_RAW_CHARS = 500


def send(proc: subprocess.Popen[str], message: dict[str, object]) -> None:
    line = json.dumps(message)
    print(f"\n--> CLIENT SENDS\n{show(line)}")
    assert proc.stdin is not None
    proc.stdin.write(line + "\n")  # the newline ends the message
    proc.stdin.flush()


def receive(proc: subprocess.Popen[str]) -> dict[str, object]:
    assert proc.stdout is not None
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("server exited without answering")
    print(f"\n<-- SERVER REPLIES\n{show(line.strip())}")
    return json.loads(line)  # type: ignore[no-any-return]


def show(line: str) -> str:
    if len(line) <= MAX_RAW_CHARS:
        return line
    return f"{line[:MAX_RAW_CHARS]} ... [cut: line is {len(line)} chars]"


def heading(text: str) -> None:
    print(f"\n{'=' * 72}\n{text}\n{'=' * 72}")


def main() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "cafe_assistant.interface.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,  # logs go to stderr; stdout is the wire
        text=True,
        encoding="utf-8",
    )
    try:
        heading("1. initialize (request, has an id): agree on version and capabilities")
        send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "raw-client", "version": "0.1.0"},
                },
            },
        )
        receive(proc)

        heading("2. notifications/initialized (notification, NO id): nothing comes back")
        send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})

        heading("3. tools/list: discover what the server offers")
        send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        listing = receive(proc)
        tools = listing["result"]["tools"]  # type: ignore[index]
        print("\n   tools found:", [t["name"] for t in tools])

        heading("4. tools/call: invoke one tool with arguments")
        send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "search_knowledge",
                    "arguments": {"query": "can I bring a dog", "top_k": 2},
                },
            },
        )
        receive(proc)

        heading("5. tools/call with a bad name: errors are reported, not crashes")
        send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "does_not_exist", "arguments": {}},
            },
        )
        receive(proc)
    finally:
        assert proc.stdin is not None
        proc.stdin.close()  # EOF tells the server to exit
        proc.wait(timeout=15)
        print(f"\nserver exited with code {proc.returncode}")


if __name__ == "__main__":
    main()
