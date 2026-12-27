"""
Scores the agent against eval/ground_truth.json.

    python eval/evaluate.py                      all questions, once
    python eval/evaluate.py --repeats 3          answers vary between runs, so repeat to see real changes
    python eval/evaluate.py --set tune           only one set

Sets: "original" (first 13), "tune" (look at these while improving the system), and
"holdout" (check only at the end, to see whether improvements carry over to new questions).
"""
import argparse
import json
import sys
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# from src.retrieval.rag import ask
from src.agents.graph import ask


def load_ground_truth(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


NUMBER_PATTERN = re.compile(r'(?<![\d.,])(\d[\d,]*(?:\.\d+)?)(?:\s*(billion))?', re.IGNORECASE)


def score_answer(answer, expected):
    """
    Checks if the expected value appears in the answer.

    Text answers (e.g. "Progressive"): case-insensitive substring match.
    Numeric answers: compared as whole numbers, so 87.1 does not match 587.1.
    Dollar figures in ground truth are in millions, so "$67.69 billion" matches
    67,685 if it is a correct rounding with at least 4 significant digits.
    """
    if not re.fullmatch(r'[\d,]+(?:\.\d+)?', expected):
        return expected.lower() in answer.lower()

    target = float(expected.replace(',', ''))
    is_dollar_figure = ',' in expected

    for number, billion in NUMBER_PATTERN.findall(answer):
        number = number.replace(',', '')
        if not billion:
            if float(number) == target:
                return True
        elif is_dollar_figure:
            decimals = len(number.partition('.')[2])
            sig_digits = len(number.replace('.', '').lstrip('0'))
            max_rounding_error = 1000 * 10 ** -decimals / 2
            if sig_digits >= 4 and abs(float(number) * 1000 - target) <= max_rounding_error + 1e-6:
                return True

    return False


def matches_expected(answer, expected):
    """expected: one string, or a list where every item must appear. "a|b" means either one is fine."""
    if isinstance(expected, str):
        expected = [expected]
    return all(any(score_answer(answer, option) for option in item.split("|")) for item in expected)


def found_right_page(sources, pages):
    """True if retrieval returned a page containing the answer, for every company involved."""
    retrieved = {(s["company"], int(s["page_number"])) for s in sources}
    return all(any((company, p) in retrieved for p in numbers) for company, numbers in pages.items())


def evaluate_question(item):
    try:
        result = ask(item["question"], company=item.get("company"))
    except Exception as e:  # one failed call should not lose the whole run
        result = {"answer": f"ERROR: {e}", "company_filter": None, "standalone_question": "", "sources": []}

    return {
        "question": item["question"],
        "set": item["set"],
        "category": item["category"],
        "expected": item["expected_answer"],
        "answer": result["answer"],
        "passed": matches_expected(result["answer"], item["expected_answer"]),
        # None = not applicable
        "page_found": found_right_page(result["sources"], item["pages"]) if item["pages"] else None,
        "company_ok": result["company_filter"] == item["expected_company"] if item["expected_company"] else None,
        "company": result["company_filter"],
        "pages_retrieved": sorted({f"{s['company']} p{int(s['page_number'])}" for s in result["sources"]}),
    }


def rate(results, field="passed"):
    values = [r[field] for r in results if r[field] is not None]
    return f"{sum(values)}/{len(values)} ({sum(values) / len(values):.0%})" if values else "n/a"


def print_groups(results, field):
    for name in dict.fromkeys(r[field] for r in results):
        group = [r for r in results if r[field] == name]
        print(f"  {name:<18} answers {rate(group):<15} right page found {rate(group, 'page_found')}")


def run_evaluation(ground_truth_path, repeats=1, only_set=None):
    questions = [q for q in load_ground_truth(ground_truth_path) if only_set in (None, q["set"])]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(evaluate_question, questions * repeats))

    print(f"\n{len(questions)} questions x {repeats} run(s)")
    print(f"Correct answers:  {rate(results)}")
    print(f"Right page found: {rate(results, 'page_found')}")
    print(f"Right company:    {rate(results, 'company_ok')}")
    print("\nBy set:")
    print_groups(results, "set")
    print("\nBy category:")
    print_groups(results, "category")

    print("\nMissed at least once:")
    hidden = 0
    for i, item in enumerate(questions):
        runs = results[i::len(questions)]
        failed = [r for r in runs if not r["passed"]]
        if failed and item["set"] == "holdout" and only_set != "holdout":
            hidden += 1  # seeing these would tempt us to tune for them
        elif failed:
            # PAGE NOT FOUND = search problem. "page found" usually means a reading problem,
            # but the search may have returned a different table from the same page.
            page = {True: "page found", False: "PAGE NOT FOUND", None: "-"}[failed[0]["page_found"]]
            print(f"  {len(runs) - len(failed)}/{len(runs)} [{item['set']}] {item['question']} ({page})")
            print(f"       expected {item['expected_answer']} | got: {failed[0]['answer'][:160]!r}")

    if hidden:
        print(f"  (+ {hidden} holdout questions, details hidden; use --set holdout to see them)")

    output = {
        "score": 100 * sum(r["passed"] for r in results) / len(results),
        "correct": sum(r["passed"] for r in results),
        "total": len(results),
        "repeats": repeats,
        "results": results,
    }
    output_path = f"eval/evaluation_results_graph_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nFull results saved to {output_path}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--set", choices=["original", "tune", "holdout"])
    args = parser.parse_args()
    run_evaluation("eval/ground_truth.json", args.repeats, args.set)
