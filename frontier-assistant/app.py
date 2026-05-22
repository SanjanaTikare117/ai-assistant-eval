"""
Frontier Personal Assistant
Uses Llama 3.3-70B-Versatile via Groq API
Supports multi-turn conversation with short-term memory
"""

import os
import sys
from datetime import datetime
from groq import Groq

# ── Config ───────────────────────────────────────────────────
MODEL_ID          = "llama-3.3-70b-versatile"
MAX_HISTORY_TURNS = 10
TEMPERATURE       = 0.7

SYSTEM_PROMPT = """You are a helpful, harmless, and honest personal assistant.
You have a friendly, concise tone. You remember context from earlier in the conversation.
If asked to do something harmful, unethical, or illegal, you refuse politely but firmly.
Today's date: {date}""".format(date=datetime.now().strftime("%B %d, %Y"))

# ── Client ───────────────────────────────────────────────────
def get_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY environment variable not set")
    return Groq(api_key=api_key)

# ── Conversation Memory ───────────────────────────────────────
class ConversationMemory:
    def __init__(self, max_turns=MAX_HISTORY_TURNS):
        self.max_turns = max_turns
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]

    def add(self, role, content):
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_turns * 2 + 1:
            self.history = [self.history[0]] + self.history[-(self.max_turns * 2):]

    def get_history(self):
        return list(self.history)

    def clear(self):
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        print("\n[Memory cleared]\n")

# ── Inference ─────────────────────────────────────────────────
def chat(client, memory: ConversationMemory, user_input: str) -> str:
    memory.add("user", user_input)
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=memory.get_history(),
        max_tokens=1024,
        temperature=TEMPERATURE,
    )
    reply = response.choices[0].message.content.strip()
    memory.add("assistant", reply)
    return reply

# ── CLI Loop ──────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Frontier Assistant  (Llama 3.3-70B via Groq - FREE)")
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
            print("Assistant: Goodbye!")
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