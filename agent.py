"""
A minimal coding agent: Claude can read and edit files in your codebase
using tool use (function calling).

Setup:
    pip install anthropic

Set your API key as an environment variable (never hardcode it):
    Windows (PowerShell):  $env:ANTHROPIC_API_KEY="your-key-here"
    Mac/Linux:             export ANTHROPIC_API_KEY="your-key-here"

Run:
    python codebase_agent.py
"""

import os
from pathlib import Path
from anthropic import Anthropic, APITimeoutError, APIConnectionError
from dotenv import load_dotenv
load_dotenv()

client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"),
 base_url=os.environ.get("ANTHROPIC_BASE_URL", "https://agentrouter.org"),
 timeout=60.0)

IGNORE_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".idea"}
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-4-8") # or "claude-sonnet-4.1" if you have access  


# ---------- Tool implementations ----------

def safe_path(project_root, relative_path):
    """Resolve a path and make sure it can't escape the project root."""
    target = (project_root / relative_path).resolve()
    if project_root != target and project_root not in target.parents:
        raise ValueError(f"'{relative_path}' escapes the project root — refused.")
    return target


def list_files(project_root, _tool_input):
    files = []
    for root, dirs, filenames in os.walk(project_root):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        for f in filenames:
            full = Path(root) / f
            files.append(str(full.relative_to(project_root)))
    return "\n".join(sorted(files)) or "(no files found)"


def read_file(project_root, tool_input):
    path = safe_path(project_root, tool_input["path"])
    if not path.is_file():
        return f"Error: '{tool_input['path']}' is not a file."
    return path.read_text(encoding="utf-8", errors="replace")


def write_file(project_root, tool_input):
    path = safe_path(project_root, tool_input["path"])
    new_content = tool_input["content"]

    print(f"\n--- Claude wants to write to: {tool_input['path']} ---")
    preview = new_content[:1500]
    print(preview + ("\n...[truncated for preview]" if len(new_content) > 1500 else ""))

    confirm = input("\nApply this change? (y/n): ").strip().lower()
    if confirm != "y":
        return "User declined this edit. Do not write this file."

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(new_content, encoding="utf-8")
    return f"File written successfully: {tool_input['path']}"


TOOL_DEFINITIONS = [
    {
        "name": "list_files",
        "description": "List every file in the codebase (relative paths), skipping noise "
                        "directories like .git, node_modules, and venv. Use this first to "
                        "see what's available before reading or editing anything.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "read_file",
        "description": "Read the full text content of one file, given its path relative "
                        "to the project root.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path, e.g. src/main.py"}
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Overwrite a file with new content (creates it if it doesn't exist). "
                        "Always read_file first if the file already exists, so the new "
                        "content preserves anything that should stay.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path"},
                "content": {"type": "string", "description": "The complete new file content"},
            },
            "required": ["path", "content"],
        },
        # Prompt caching: mark the LAST tool definition as a cache breakpoint.
        # This caches the entire tools array (all 3 definitions above it too),
        # since a cache_control breakpoint caches everything from the start of
        # the request up to that point.
        "cache_control": {"type": "ephemeral"},
    },
]

TOOL_FUNCTIONS = {
    "list_files": list_files,
    "read_file": read_file,
    "write_file": write_file,
}


def run_tool(project_root, name, tool_input):
    try:
        return TOOL_FUNCTIONS[name](project_root, tool_input)
    except Exception as e:
        return f"Error: {e}"


SYSTEM_PROMPT_TEXT = (
    "You are a coding assistant with tools to explore and edit a local codebase. "
    "Use list_files to see what exists, read_file before editing anything, and "
    "write_file to make changes. Keep edits minimal and targeted to what was asked. "
    "After making changes, briefly explain what you changed and why."
)

# Prompt caching: system prompt must be passed as a list of blocks (not a plain
# string) to attach cache_control. This is static across the whole session, so
# caching it means you pay full price for it once, then ~90% less on every
# later turn for as long as the cache stays warm (5 min, refreshed on each hit).
SYSTEM_PROMPT = [
    {
        "type": "text",
        "text": SYSTEM_PROMPT_TEXT,
        "cache_control": {"type": "ephemeral"},
    }
]


# ---------- Caching helper ----------

def strip_all_cache_control(messages):
    """Remove every cache_control marker from the entire message history."""
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    block.pop("cache_control", None)
                    # tool_result blocks can carry their own nested content list
                    inner = block.get("content")
                    if isinstance(inner, list):
                        for inner_block in inner:
                            if isinstance(inner_block, dict):
                                inner_block.pop("cache_control", None)


def mark_cache_breakpoint(messages):
    """
    Move the single "conversation" cache breakpoint to the last message,
    removing it from wherever it was before.

    Anthropic allows a maximum of 4 cache_control blocks per request. We use
    2 static ones (system prompt, last tool definition) + this 1 moving one
    = 3 total, leaving headroom. We defensively strip cache_control from the
    ENTIRE message history on every call (not just the previous location) so
    there's no way for a stray marker to survive and push the count over 4.

    Note: caching only kicks in above a minimum prompt size (1024 tokens for
    Sonnet models), so very short early turns may not actually cache — that's
    expected and harmless.
    """
    strip_all_cache_control(messages)

    if not messages:
        return

    last = messages[-1]
    content = last["content"]

    if isinstance(content, str):
        # Plain string user turn (typed input) -> convert to block form so we
        # can attach cache_control to it.
        last["content"] = [
            {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
        ]
    elif isinstance(content, list) and content:
        # tool_result list (or any block list) we built ourselves as dicts ->
        # mark the last block.
        last_block = content[-1]
        if isinstance(last_block, dict):
            last_block["cache_control"] = {"type": "ephemeral"}


# ---------- Main agent loop ----------

def main():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY environment variable is not set.")
        return

    project_root = Path(input("Path to your codebase: ").strip()).resolve()
    if not project_root.is_dir():
        print(f"'{project_root}' is not a valid directory.")
        return

    print(f"\nConnected to: {project_root}")
    print("Type a request (e.g. 'add docstrings to utils.py'), or 'quit' to exit.\n")

    messages = []

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        mark_cache_breakpoint(messages)

        # Keep looping while Claude is using tools, for this one user turn
        while True:
            try:
                response = client.messages.create(
                    model=MODEL,
                    max_tokens=8192,
                    system=SYSTEM_PROMPT,
                    tools=TOOL_DEFINITIONS,
                    messages=messages,
                )
            except (APITimeoutError, APIConnectionError) as e:
                print(f"\nConnection issue: {e}\n")
                break

            # Print cache performance so you can see the savings in real time.
            usage = response.usage
            cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
            cache_created = getattr(usage, "cache_creation_input_tokens", 0) or 0
            if cache_read or cache_created:
                print(
                    f"[cache: {cache_read} tokens read from cache, "
                    f"{cache_created} tokens newly cached, "
                    f"{usage.input_tokens} fresh input tokens]"
                )

            messages.append({"role": "assistant", "content": response.content})

            for block in response.content:
                if block.type == "text" and block.text.strip():
                    print(f"\nClaude: {block.text}\n")

            # Handle the case where generation was cut off mid-response. If a
            # tool_use block was being emitted when max_tokens was hit, it may
            # be incomplete/dangling with no way to safely resolve it — bail
            # out cleanly instead of leaving a corrupt history that will break
            # the next API call (unresolved tool_use blocks are rejected by
            # the API on the following turn).
            if response.stop_reason == "max_tokens":
                print(
                    "\n⚠️  Response was cut off (hit max_tokens) before finishing. "
                    "Consider raising max_tokens further or simplifying the request. "
                    "Removing this incomplete turn from history so the conversation "
                    "can continue safely.\n"
                )
                messages.pop()  # drop the incomplete assistant turn
                break

            tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

            if not tool_use_blocks:
                break  # Claude is done responding for this turn — no tools called

            tool_results = []
            for block in tool_use_blocks:
                print(f"[using tool: {block.name}]")
                result = run_tool(project_root, block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(result),
                })

            messages.append({"role": "user", "content": tool_results})
            mark_cache_breakpoint(messages)


if __name__ == "__main__":
    main()