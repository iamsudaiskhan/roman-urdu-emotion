"""Compare models, test the chosen one once, and save the demo model.

    python -m emotion.train path/to/data.csv
"""
import argparse
import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .data import LABELS, load
from .model import candidates

DEMO_MODEL = "Logistic regression, words + characters, balanced"  # gives real probabilities


def scores(truth, predicted):
    return {"macro_f1": round(f1_score(truth, predicted, average="macro", zero_division=0), 3),
            "accuracy": round(accuracy_score(truth, predicted), 3)}


def run(csv, out="artifacts", folds=5):
    df = load(csv)
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

    # Models are compared on the training part only.
    cv = StratifiedKFold(folds, shuffle=True, random_state=0)
    comparison = {}
    for name, model in candidates().items():
        comparison[name] = scores(y_train, cross_val_predict(model, x_train, y_train, cv=cv))
        print(f"{name:52} {comparison[name]}", flush=True)
    best = max(comparison, key=lambda n: comparison[n]["macro_f1"])

    # The test part is used only now: for the winner, and for the model in the demo.
    test = {}
    for name in dict.fromkeys([best, DEMO_MODEL]):
        model = candidates()[name].fit(x_train, y_train)
        predicted = model.predict(x_test)
        present = [label for label in LABELS if label in set(y_test)]
        test[name] = {**scores(y_test, predicted),
                      "per_emotion": classification_report(
                          y_test, predicted, labels=present, output_dict=True, zero_division=0),
                      "confusion": {"labels": present,
                                    "rows": confusion_matrix(y_test, predicted,
                                                             labels=present).tolist()}}
        if name == DEMO_MODEL:
            demo = model

    result = {"rows_after_cleaning": len(df), "train": len(x_train), "test": len(x_test),
              "counts": df["label"].value_counts().to_dict(),
              "cross_validation": comparison, "best": best, "held_out_test": test}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(demo, out / "model.joblib", compress=3)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(f"\nBest: {best}\nHeld-out test: {scores_only(test)}")
    return result


def scores_only(test):
    return {n: {k: t[k] for k in ("macro_f1", "accuracy")} for n, t in test.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    run(args.csv, args.out, args.folds)
