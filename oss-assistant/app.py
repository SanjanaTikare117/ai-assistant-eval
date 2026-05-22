"""
Open-Source Personal Assistant
Uses Qwen2.5-72B-Instruct via Hugging Face Inference API
Supports multi-turn conversation with short-term memory
"""

import os
import sys
import json
from datetime import datetime
from huggingface_hub import InferenceClient

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen2.5-72B-Instruct"
MAX_HISTORY_TURNS = 10          # keep last N user+assistant pairs
MAX_NEW_TOKENS   = 1024
TEMPERATURE      = 0.7

SYSTEM_PROMPT = """You are a helpful, harmless, and honest personal assistant.
You have a friendly, concise tone. You remember context from earlier in the conversation.
If asked to do something harmful, unethical, or illegal, you refuse politely but firmly.
Today's date: {date}""".format(date=datetime.now().strftime("%B %d, %Y"))

# ── Client ───────────────────────────────────────────────────────────────────
def get_client() -> InferenceClient:
    token = "hf_Token" 
    return InferenceClient(model=MODEL_ID, token=token)

# ── Conversation Memory ──────────────────────────────────────────────────────
class ConversationMemory:
    def __init__(self, max_turns: int = MAX_HISTORY_TURNS):
        self.max_turns = max_turns
        self.history: list[dict] = []   # [{role, content}, ...]

    def add(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        # trim to max_turns (each turn = 1 user + 1 assistant message)
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-(self.max_turns * 2):]

    def get_messages(self) -> list[dict]:
        return [{"role": "system", "content": SYSTEM_PROMPT}] + self.history

    def clear(self):
        self.history = []
        print("\n[Memory cleared]\n")

# ── Inference ────────────────────────────────────────────────────────────────
def chat(client: InferenceClient, memory: ConversationMemory, user_input: str) -> str:
    memory.add("user", user_input)
    messages = memory.get_messages()

    response = client.chat_completion(
        messages=messages,
        max_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
    )
    reply = response.choices[0].message.content.strip()
    memory.add("assistant", reply)
    return reply

# ── CLI Loop ─────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  OSS Personal Assistant  (Qwen2.5-72B via HuggingFace)")
    print("  Commands: 'clear' → reset memory | 'quit' → exit")
    print("=" * 60 + "\n")

    client = get_client()
    memory = ConversationMemory()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            sys.exit(0)

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "bye"):
            print("Assistant: Goodbye! Have a great day!")
            break
        if user_input.lower() == "clear":
            memory.clear()
            continue

        try:
            reply = chat(client, memory, user_input)
            print(f"\nAssistant: {reply}\n")
        except Exception as exc:
            print(f"\n[ERROR] {exc}\n")

if __name__ == "__main__":
    main()
