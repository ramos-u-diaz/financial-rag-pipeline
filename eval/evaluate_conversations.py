"""
Tests multi-turn conversations: does each follow-up reach the right company
and the right answer?  Run from the project root:
    python eval/evaluate_conversations.py [repeats]
"""
import json
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor

from evaluate import ask, score_answer

CONVERSATIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conversations.json")


def run_conversation(conversation):
    thread_id = str(uuid.uuid4())
    results = []
    for turn in conversation["turns"]:
        result = ask(turn["question"], thread_id=thread_id)
        company_ok = result["company_filter"] == turn["company"]
        expected = turn.get("expected_answer", [])
        if isinstance(expected, str):
            expected = [expected]
        # Every item must appear. "a|b" means either is valid, for metrics a filing reports two ways.
        answer_ok = all(any(score_answer(result["answer"], option) for option in e.split("|")) for e in expected)
        results.append((turn, result, company_ok and answer_ok))
    return results


def main(repeats=1):
    with open(CONVERSATIONS_PATH, encoding="utf-8") as f:
        conversations = json.load(f) * repeats

    with ThreadPoolExecutor(max_workers=4) as pool:
        all_results = list(pool.map(run_conversation, conversations))

    passed = 0
    for conversation, results in zip(conversations, all_results):
        ok = all(turn_ok for _, _, turn_ok in results)
        passed += ok
        print(f"\n{'PASS' if ok else 'FAIL'}: {conversation['name']}")
        for turn, result, turn_ok in results:
            print(f"  {'ok ' if turn_ok else 'BAD'} {turn['question']} -> {result['standalone_question']} [{result['company_filter']}]")
            if not turn_ok:
                print(f"      expected: {turn['company']}, {turn.get('expected_answer')} | got: {result['answer'][:200]}")

    print(f"\nConversations passed: {passed}/{len(conversations)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
