"""
Chat with the RAG agent in the terminal.

Run from the project root:  python chat.py
Commands: "new" starts a fresh conversation, "quit" exits.
"""
import uuid

print("Loading models...")
from src.agents.graph import ask


def main():
    thread_id = str(uuid.uuid4())
    print('\nAsk about the Apple, Allstate, or Progressive 2025 10-K. ("new" = start over, "quit" = exit)')

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit"):
            break
        if question.lower() == "new":
            thread_id = str(uuid.uuid4())
            print("Started a new conversation.")
            continue

        try:
            result = ask(question, thread_id=thread_id)
        except Exception as e:
            print(f"Something went wrong: {e}")
            continue

        if result["standalone_question"] != question:
            print(f"  (understood as: {result['standalone_question']})")
        print(f"\nAssistant: {result['answer']}")


if __name__ == "__main__":
    main()
