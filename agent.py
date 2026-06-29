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

client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"), timeout=60.0)

IGNORE_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".idea"}
MODEL = "claude-sonnet-4-6"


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


SYSTEM_PROMPT = (
    "You are a coding assistant with tools to explore and edit a local codebase. "
    "Use list_files to see what exists, read_file before editing anything, and "
    "write_file to make changes. Keep edits minimal and targeted to what was asked. "
    "After making changes, briefly explain what you changed and why."
)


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

        # Keep looping while Claude is using tools, for this one user turn
        while True:
            try:
                response = client.messages.create(
                    model=MODEL,
                    max_tokens=4096,
                    system=SYSTEM_PROMPT,
                    tools=TOOL_DEFINITIONS,
                    messages=messages,
                )
            except (APITimeoutError, APIConnectionError) as e:
                print(f"\nConnection issue: {e}\n")
                break

            messages.append({"role": "assistant", "content": response.content})

            for block in response.content:
                if block.type == "text" and block.text.strip():
                    print(f"\nClaude: {block.text}\n")

            if response.stop_reason != "tool_use":
                break  # Claude is done responding for this turn

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"[using tool: {block.name}]")
                    result = run_tool(project_root, block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": str(result),
                    })

            messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    main()