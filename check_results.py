"""Check the reference split and saved notebook results without loading pickles."""
import csv
import json
import re
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent


def notebook_counts():
    notebook = json.loads((ROOT / "GradientBoosting_Tree.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if "confusion_matrix(y_test, y_pred)" in "".join(cell.get("source", [])):
            for output in cell.get("outputs", []):
                raw = "".join(output.get("data", {}).get("text/plain", []))
                match = re.fullmatch(
                    r"array\(\[\[\s*(\d+),\s*(\d+)\],\s*\[\s*(\d+),\s*(\d+)\]\]\)", raw.strip()
                )
                if match:
                    return tuple(map(int, match.groups()))
    raise ValueError("No 2x2 confusion matrix output found in the notebook")


def check():
    with (ROOT / "HR.csv").open(encoding="utf-8-sig", newline="") as source:
        labels = [r["Attrition"] for r in csv.DictReader(source)]
    assert len(labels) == 1470 and set(labels) == {"No", "Yes"}
    train, test = train_test_split(labels, test_size=0.2, random_state=42)
    assert len(train) == 1176 and len(test) == 294
    tn, fp, fn, tp = notebook_counts()
    assert (test.count("No"), test.count("Yes")) == (tn + fp, fn + tp) == (255, 39)
    # Reconstruct only the aggregate counts, never any person's predictions.
    actual = [0] * (tn + fp) + [1] * (fn + tp)
    predicted = [0] * tn + [1] * fp + [0] * fn + [1] * tp
    assert confusion_matrix(actual, predicted).tolist() == [[249, 6], [30, 9]]
    for metric, expected in [(accuracy_score, "87.76%"), (precision_score, "60.00%"),
                             (recall_score, "23.08%")]:
        score = f"{metric(actual, predicted):.2%}"
        assert score == expected, (metric.__name__, score)
        print(metric.__name__, score)


if __name__ == "__main__":
    check()
