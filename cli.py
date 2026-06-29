"""Interactive REPL entrypoint for miniagent."""

import sys

# Import built-in tools so they self-register before the agent is created.
import miniagent.tools.builtin  # noqa: F401
from miniagent.agent import Agent


def main() -> None:
    """Start the interactive REPL."""
    print("miniagent REPL — type 'exit' or 'quit' to leave.\n")
    try:
        agent = Agent()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    while True:
        try:
            user_input = input("> ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        stripped = user_input.strip()
        if stripped.lower() in ("exit", "quit", "q"):
            print("Goodbye.")
            break
        if not stripped:
            continue

        result = agent.run(stripped)
        print("\n" + result["answer"])
        print(f"(iterations={result['iterations']}, stop_reason={result['stop_reason']})")


if __name__ == "__main__":
    main()
