import json
import sys
import os
import re

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# from src.retrieval.rag import ask
from src.agents.graph import ask


def load_ground_truth(path):
    with open(path, 'r') as f:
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


def run_evaluation(ground_truth_path):
    """
    Runs every question through the RAG pipeline and scores the results.
    Company filter is applied per question when specified in ground truth.
    """
    ground_truth = load_ground_truth(ground_truth_path)

    print("="*60)
    print("RAG PIPELINE EVALUATION")
    print("="*60)

    results = []
    correct = 0
    category_stats = {}

    for i, item in enumerate(ground_truth):
        category = item.get("category") 
        company = item.get("company")   # None for cross-company questions
        print(f"\nQuestion {i+1}/{len(ground_truth)}: {item['question']}")
        if company:
            print(f"Company filter: {company}")

        # Run through the pipeline with company filter
        result = ask(item['question'], company=company)
        answer = result['answer']

        # Score it
        passed = score_answer(answer, item['expected_answer'])

        # Track by category stats
        category_stats.setdefault(category, {"correct": 0, "total": 0})
        category_stats[category]["total"] += 1

        if passed:
            correct += 1
            category_stats[category]["correct"] += 1

        results.append({
            "question": item['question'],
            "company_filter": company,
            "expected": item['expected_answer'],
            "answer": answer,
            "passed": passed,
            "sources_retrieved": [
                f"{s['company']} | {s['source']} p{s['page_number']} (rerank: {s.get('rerank_score')})"
                for s in result['sources']
            ]
        })

        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"Status: {status}")
        print(f"Expected to contain: {item['expected_answer']}")
        print(f"Answer: {answer[:200]}...")

    # Summary
    score = correct / len(ground_truth) * 100
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Score: {correct}/{len(ground_truth)} ({score:.1f}%)")
    print("\nBy Category:")
    for category, stats in category_stats.items():
        cat_score = stats["correct"] / stats["total"] * 100
        print(f"  {category:<20}: {stats['correct']}/{stats['total']} ({cat_score:.1f}%)")

    print("\nDetailed Results:")
    for r in results:
        status = "✓" if r['passed'] else "✗"
        company_label = f"[{r['company_filter']}]" if r['company_filter'] else "[All]"
        print(f"  {status} {company_label} {r['question']}")

    output = {
        "score": score,
        "correct": correct,
        "total": len(ground_truth),
        "results": results, 
        "category_stats": category_stats
    }

    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"eval/evaluation_results_graph_{timestamp}.json"

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nFull results saved to {output_path}")
    return output


if __name__ == "__main__":
    run_evaluation("eval/ground_truth.json")