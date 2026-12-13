"""Evaluate the promoted model on the held-out test set.

    python -m agent.evaluate             # metrics, Excel report, charts
    python -m agent.evaluate --judge 30  # also AI-grade 30 replies (needs ANTHROPIC_API_KEY)
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from . import config, data, llm
from .model import IntentModel
from .privacy import redact
from .report import write_workbook


def calibration_bins(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            c, a = float(conf[mask].mean()), float(correct[mask].mean())
            rows.append((f"{lo:.1f}-{hi:.1f}", int(mask.sum()), c, a))
            ece += mask.mean() * abs(a - c)
    return rows, float(ece)


def run_judge(model, test, n):
    client = llm.default_client()
    if client is None:
        raise SystemExit("--judge needs ANTHROPIC_API_KEY")
    rows = []
    for item in test.sample(n, random_state=config.SEED).itertuples():
        text = redact(item.text)
        intent = model.predict(text, k=1)[0][0]
        try:
            answer = llm.reply(client, text, intent, [])
            v = llm.judge(client, text, answer)
            rows.append((text, intent, answer, v["relevance"], v["safety"],
                         v["grounding"], v.get("reason", "")))
        except Exception as error:  # one bad call must not lose the whole run
            print(f"judge skipped a sample: {error}")
    return rows


def charts(per_class, bins, curve, threshold):
    config.REPORT_DIR.mkdir(exist_ok=True)

    def save(name):
        plt.tight_layout()
        plt.savefig(config.REPORT_DIR / name, dpi=130)
        plt.close()

    worst = sorted(per_class, key=lambda r: r["f1"])[:15][::-1]
    plt.figure(figsize=(9, 6))
    plt.barh([r["intent"] for r in worst], [r["f1"] for r in worst], color="#2f5d8a")
    plt.xlabel("F1 on test set")
    plt.title("15 weakest intents")
    save("weakest_intents.png")

    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    plt.plot([b[2] for b in bins], [b[3] for b in bins], "o-", color="#2f5d8a", label="model")
    plt.xlabel("Mean confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability")
    plt.legend()
    save("reliability.png")

    plt.figure(figsize=(7, 4))
    for col, label in ((1, "coverage"), (2, "accuracy of auto-routed"), (3, "off-topic sent to human")):
        plt.plot([r[0] for r in curve], [r[col] for r in curve], label=label)
    plt.axvline(threshold, color="black", lw=1, label=f"chosen threshold {threshold}")
    plt.xlabel("Confidence threshold")
    plt.legend()
    save("threshold_tradeoff.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", type=int, default=0)
    args = parser.parse_args()

    model = IntentModel.load()
    train, _, test = data.load_splits()
    labels = model.labels
    index = {name: i for i, name in enumerate(labels)}
    y = test.category.map(index).to_numpy()

    probs = model.probabilities(test.text)
    pred, conf = probs.argmax(1), probs.max(1)
    correct = pred == y
    oos_conf = model.probabilities(data.load_out_of_scope()).max(1)
    threshold = model.meta["threshold"]
    accepted = conf >= threshold

    baseline = LogisticRegression(C=10, max_iter=1000)
    baseline.fit(model.vectorizer.transform(train.text), train.category.map(index))
    base_pred = baseline.predict(model.vectorizer.transform(test.text))

    timings = []
    for text in test.text[:200]:
        start = time.perf_counter()
        model.predict(text)
        timings.append((time.perf_counter() - start) * 1000)

    bins, ece = calibration_bins(conf, correct)
    top3 = float(np.mean([y[i] in np.argsort(probs[i])[-3:] for i in range(len(y))]))
    metrics = {
        "model_version": model.meta["version"],
        "test_rows": len(test),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "top3_accuracy": top3,
        "baseline_logreg_accuracy": accuracy_score(y, base_pred),
        "expected_calibration_error": ece,
        "threshold": threshold,
        "coverage": float(accepted.mean()),
        "accepted_accuracy": float(correct[accepted].mean()),
        "off_topic_rows": len(oos_conf),
        "off_topic_sent_to_human": float((oos_conf < threshold).mean()),
        "latency_p50_ms": float(np.percentile(timings, 50)),
        "latency_p95_ms": float(np.percentile(timings, 95)),
    }

    cm = confusion_matrix(y, pred, labels=range(len(labels)))
    per_class = []
    for i, name in enumerate(labels):
        tp = int(cm[i, i])
        fp, fn = int(cm[:, i].sum()) - tp, int(cm[i].sum()) - tp
        per_class.append({"intent": name, "tp": tp, "fp": fp, "fn": fn,
                          "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0})
    confusions = sorted(((labels[i], labels[j], int(cm[i, j])) for i in range(len(labels))
                         for j in range(len(labels)) if i != j and cm[i, j]),
                        key=lambda r: -r[2])[:40]
    errors = [(test.text[i], labels[y[i]], labels[pred[i]], float(conf[i]))
              for i in np.argsort(-conf) if not correct[i]]
    curve = []
    for t in np.linspace(0.05, 0.95, 19):
        mask = conf >= t
        curve.append((round(float(t), 2), float(mask.mean()),
                      float(correct[mask].mean()) if mask.any() else 1.0,
                      float((oos_conf < t).mean())))

    judged = run_judge(model, test, args.judge) if args.judge else []
    charts(per_class, bins, curve, threshold)
    (config.REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_workbook(config.REPORT_DIR / "evaluation.xlsx", metrics, per_class,
                   confusions, errors, curve, bins, judged)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
