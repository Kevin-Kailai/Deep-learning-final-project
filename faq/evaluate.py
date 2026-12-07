import argparse
import csv
import json
import math
import os
import statistics
import time

from .data import RESULTS, ROOT, load_faqs, load_shopping_queries, write_json
from .retrieval import METHODS, Engine, available_methods, choose_answer


# 端到端评测
def run_queries(engine, queries, method, top_k):
    rows = []
    for query in queries:
        started = time.perf_counter()
        matches = engine.rank(query.text, method, top_k)
        rows.append((query, matches, (time.perf_counter() - started) * 1000))
    return rows


def answer_metrics(rows, threshold):
    known = unknown = top1 = recall = correct = rejected = answered = 0
    for query, matches, _ in rows:
        selected = choose_answer(matches, threshold)
        answered += selected is not None
        if query.faq_id is None:
            unknown += 1
            rejected += selected is None
            continue
        known += 1
        candidate_ids = [match.faq.id for match in matches]
        recall += query.faq_id in candidate_ids
        top1 += bool(matches) and matches[0].faq.id == query.faq_id
        correct += selected is not None and selected.id == query.faq_id
    if not known or not unknown:
        raise ValueError("购物评测需要同时包含库内和库外问句。")
    durations = sorted(latency for _, _, latency in rows)
    return {
        "questions": len(rows), "in_scope": known, "out_of_scope": unknown,
        "recall_at_k": recall / known, "top1_accuracy": top1 / known,
        "correct_answer_rate": correct / known, "out_of_scope_false_answer_rate": (unknown - rejected) / unknown,
        "answer_precision": correct / answered if answered else 0.0,
        "balanced_score": (correct / known + rejected / unknown) / 2,
        "median_latency_ms": statistics.median(durations),
        "p95_latency_ms": durations[math.ceil(0.95 * len(durations)) - 1],
    }


def validation_threshold(rows):
    top_scores = {matches[0].score for _, matches, _ in rows if matches}
    thresholds = sorted(top_scores | {math.nextafter(max(top_scores), math.inf)})
    best_key = (-1, -1, -1)
    for threshold in thresholds:
        metrics = answer_metrics(rows, threshold)
        key = (metrics["balanced_score"], -metrics["out_of_scope_false_answer_rate"], metrics["correct_answer_rate"])
        if key > best_key:
            best_key = key
            best = (threshold, metrics)
    return best


def write_predictions(rows):
    fields = ("method", "question", "expected_id", "top1_id", "top1_score", "returned_id", "candidate_ids", "latency_ms")
    with (RESULTS / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# 实验图
def plot_metrics(results, top_k):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"bm25": "BM25", "bge": "BGE", "rerank_afqmc": "BGE + MacBERT", "rerank": "BGE + MacBERT\n(shop adapted)"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    display = (
        ("recall_at_k", f"Recall@{top_k}", "#38736b"),
        ("top1_accuracy", "Top-1", "#738ca3"),
        ("correct_answer_rate", "Returned correct", "#b6744b"),
    )
    width = 0.24
    positions = range(len(results))
    for i, (key, label, color) in enumerate(display):
        values = [100 * entry["test"][key] for entry in results.values()]
        bars = axes[0].bar([x + (i - 1) * width for x in positions], values, width, label=label, color=color)
        axes[0].bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    values = [100 * entry["test"]["out_of_scope_false_answer_rate"] for entry in results.values()]
    bars = axes[1].bar(positions, values, width=0.46, color="#b6744b")
    axes[1].bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
    for ax in axes:
        ax.set_xticks(list(positions), [titles[method] for method in results], fontsize=8)
        ax.set_ylim(0, 110)
        ax.set_ylabel("%")
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    axes[0].set_title("In-scope questions")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=3, fontsize=8, frameon=False)
    axes[1].set_title("Out-of-scope false answers")
    fig.savefig(RESULTS / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="对比购物 FAQ 检索和重排序")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    faqs = load_faqs()
    if not 1 <= args.top_k <= len(faqs):
        parser.error(f"top-k 必须在 1 至 {len(faqs)} 之间。")
    splits = load_shopping_queries(faqs)
    engine = Engine(faqs=faqs, device=args.device)
    methods = {}
    predictions = []
    for method in available_methods():
        engine.rank(splits["train"][0].text, method, args.top_k)
        validation = run_queries(engine, splits["dev"], method, args.top_k)
        threshold, dev_metrics = validation_threshold(validation)
        test = run_queries(engine, splits["test"], method, args.top_k)
        methods[method] = {"threshold": threshold, "validation": dev_metrics, "test": answer_metrics(test, threshold)}
        print(METHODS[method], json.dumps(methods[method]["test"], ensure_ascii=False), flush=True)
        for query, matches, latency in test:
            returned = choose_answer(matches, threshold)
            predictions.append({
                "method": method, "question": query.text, "expected_id": query.faq_id,
                "top1_id": matches[0].faq.id, "top1_score": f"{matches[0].score:.6f}",
                "returned_id": returned.id if returned else None,
                "candidate_ids": " ".join(match.faq.id for match in matches), "latency_ms": f"{latency:.3f}",
            })

    default_method = max(methods, key=lambda method: (
        methods[method]["validation"]["balanced_score"],
        -methods[method]["validation"]["out_of_scope_false_answer_rate"],
    ))
    write_json(RESULTS / "comparison.json", {
        "top_k": args.top_k, "selected_by_validation": default_method, "device": args.device, "methods": methods,
    })
    write_predictions(predictions)
    plot_metrics(methods, args.top_k)
    print(f"results={RESULTS} | selected_by_validation={default_method}", flush=True)


if __name__ == "__main__":
    main()
