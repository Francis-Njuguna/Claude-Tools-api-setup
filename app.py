"""
Simple chatbot that answers questions based on the content of a URL.

Setup:
    pip install anthropic requests beautifulsoup4

Before running, set your API key as an environment variable (never hardcode it):
    Windows (PowerShell):  $env:ANTHROPIC_API_KEY="your-key-here"
    Mac/Linux:             export ANTHROPIC_API_KEY="your-key-here"

Run:
    python url_chatbot.py
"""

import os
from anthropic import Anthropic
from dotenv import load_dotenv
load_dotenv()

client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))



def main():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY environment variable is not set.")
        return

 
    content = input("Enter the content: ")
    answer = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": content}],
        )
    print(answer.content[0].text)

if __name__ == "__main__":
    main()