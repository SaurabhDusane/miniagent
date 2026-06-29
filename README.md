# miniagent

A minimal tool-calling ReAct agent built from scratch on the raw Anthropic SDK — no LangChain, no LangGraph, no agent framework.

## Why build the loop by hand?

Most real-world agents sit on top of thick frameworks. That is fine until you need to understand exactly how tool results are fed back, how the model decides to stop, or how a runaway loop is detected. `miniagent` implements the ReAct loop directly against Anthropic's Messages API so every decision is explicit and testable.

## ReAct loop

```
User
 │
 ▼
┌─────────────────┐
│ 1. Append user  │
│    turn to      │
│    memory       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐      tool_use
│ 2. Call Claude  │────────────────┐
│    with tools   │                │
└────────┬────────┘                │
         │ end_turn                 │
         ▼                          ▼
┌─────────────────┐      ┌─────────────────┐
│ 3. Return final │      │ 3. Execute each │
│    text answer  │      │    tool         │
└─────────────────┘      └────────┬────────┘
                                    │
                                    ▼
                           ┌─────────────────┐
                           │ 4. Append tool  │
                           │    results to   │
                           │    memory       │
                           └─────────────────┘
                                    │
                                    ▼
                           ┌─────────────────┐
                           │ 5. Go back to   │
                           │    step 2       │
                           └─────────────────┘
```

## Setup

```bash
git clone https://github.com/SaurabhDusane/miniagent.git
cd miniagent
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
```

Copy the example environment file and add your Anthropic API key:

```bash
cp .env.example .env
# edit .env
ANTHROPIC_API_KEY=sk-ant-...
```

`.env` is already in `.gitignore`, so your key will never be committed.

## Run the REPL

```bash
python cli.py
```

## Example transcript

```text
> What is 2 ** 16?

The answer is 65536.
(iterations=1, stop_reason=end_turn)

> Write a file called answer.txt containing the result of 123 * 456.

I wrote the result to answer.txt.
(iterations=3, stop_reason=end_turn)

> exit
Goodbye.
```

## Run the tests

```bash
python -m pytest tests/ -v
```

## Design decisions

- **Raw Anthropic SDK.** No framework between the agent and the Messages API. The entire loop is ~200 lines of Python and easy to trace.
- **Automatic tool schemas.** The `@tool` decorator in `miniagent/tools/registry.py` builds Anthropic-compatible JSON schemas from function signatures and docstrings, so adding a new tool is one function and one docstring.
- **Errors are signals.** Tool exceptions are caught and returned as `tool_result` error blocks. This lets the model recover instead of crashing the agent.
- **Loop detection.** Repeated identical tool calls are detected by comparing the last two turns. If the same call is made twice in a row, the agent aborts with `stop_reason=loop_detected`.
- **Memory trimming.** `ConversationMemory` trims the oldest assistant/tool-result pairs once the conversation exceeds the token budget, always keeping the system prompt and the latest user turn.
- **Safe code execution.** `run_python` writes code to a temporary file and runs it in a separate `python` subprocess with a timeout. Code never executes in the agent process.
- **Structured tracing.** `Tracer` writes every model response, tool execution, and finish event to a JSONL file (`miniagent_trace.jsonl`) and pretty-prints the same events to stderr.

## Project structure

```
miniagent/
  __init__.py
  agent.py          # ReAct loop
  tools/
    __init__.py
    registry.py     # @tool decorator + JSON schema generation
    builtin.py      # calculator, read_file, write_file, run_python, web_search
  memory.py         # conversation history + token-budget trimming
  tracing.py        # structured step/tool trace logging
  config.py         # model, max_iterations, token budget
cli.py              # interactive REPL
```
