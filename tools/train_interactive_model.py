# Fit the interactive dermatology models on the training split only.
# This script is not part of the website. It writes app/interactive-model.json
# and tools/prediction-reference.json. It does not edit dermatology.json
# or model-results.json.

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/tmp/sklearn-train")
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "app" / "dermatology.json"
RESULTS_PATH = ROOT / "app" / "model-results.json"
MODEL_PATH = ROOT / "app" / "interactive-model.json"
REFERENCE_PATH = ROOT / "tools" / "prediction-reference.json"

CLASS_NAMES = {
    1: "Psoriasis",
    2: "Seborrheic dermatitis",
    3: "Lichen planus",
    4: "Pityriasis rosea",
    5: "Chronic dermatitis",
    6: "Pityriasis rubra pilaris",
}


def load_rows():
    rows = json.loads(DATA_PATH.read_text())
    keys = [key for key in rows[0].keys() if key != "class"]
    clinical = keys[:11] + [keys[-1]]
    histo = keys[11:-1]
    if len(clinical) != 12 or len(histo) != 22 or len(keys) != 34:
        raise SystemExit(f"Unexpected feature layout: clinical={len(clinical)} histo={len(histo)}")
    y = np.array([row["class"] for row in rows], dtype=int)
    return rows, keys, clinical, histo, y


def matrix(rows, features):
    columns = []
    for name in features:
        column = []
        for row in rows:
            value = row[name]
            column.append(np.nan if value is None else value)
        columns.append(column)
    return np.asarray(columns, dtype=float).T


def allowed_values(rows, name):
    found = sorted({row[name] for row in rows if row[name] is not None})
    return [int(value) for value in found]


def nearest(value, choices):
    return min(choices, key=lambda choice: (abs(choice - value), choice))


def make_pipeline():
    classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000)
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", classifier),
        ]
    )


def mean_log10(estimator, features, labels):
    probabilities = estimator.predict_proba(features)
    class_list = list(estimator.named_steps["clf"].classes_)
    columns = np.array([class_list.index(label) for label in labels])
    chosen = probabilities[np.arange(len(labels)), columns]
    return float(np.mean(np.log10(np.clip(chosen, 1e-15, None))))


def fit_model(features, labels):
    pipeline = make_pipeline()
    pipeline.fit(features, labels)
    imputer = pipeline.named_steps["imputer"]
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["clf"]
    if classifier.n_iter_.max() >= 5000:
        raise SystemExit("lbfgs hit max_iter=5000 before converging")
    return {
        "pipeline": pipeline,
        "classes": [int(value) for value in classifier.classes_],
        "medians": [float(value) for value in imputer.statistics_],
        "means": [float(value) for value in scaler.mean_],
        "scales": [float(value) for value in scaler.scale_],
        "intercepts": [float(value) for value in classifier.intercept_],
        "coefficients": [[float(value) for value in row] for row in classifier.coef_],
        "iterations": int(classifier.n_iter_.max()),
    }


def rounded_metrics(pipeline, features, labels):
    predicted = pipeline.predict(features)
    return {
        "accuracy": accuracy_score(labels, predicted),
        "macroF1": f1_score(labels, predicted, average="macro"),
        "balancedAccuracy": balanced_accuracy_score(labels, predicted),
        "averageLog10Likelihood": mean_log10(pipeline, features, labels),
    }


def cv_means(features, labels):
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    pipeline = make_pipeline()
    accuracy = cross_val_score(pipeline, features, labels, cv=splitter, scoring="accuracy")
    macro = cross_val_score(pipeline, features, labels, cv=splitter, scoring="f1_macro")
    balanced = cross_val_score(pipeline, features, labels, cv=splitter, scoring="balanced_accuracy")

    def log_scorer(estimator, x_values, y_values):
        return mean_log10(estimator, x_values, y_values)

    likelihood = cross_val_score(pipeline, features, labels, cv=splitter, scoring=log_scorer)
    return {
        "accuracy": {"mean": float(accuracy.mean()), "sd": float(accuracy.std(ddof=1))},
        "macroF1": {"mean": float(macro.mean()), "sd": float(macro.std(ddof=1))},
        "balancedAccuracy": {"mean": float(balanced.mean()), "sd": float(balanced.std(ddof=1))},
        "averageLog10Likelihood": {"mean": float(likelihood.mean()), "sd": float(likelihood.std(ddof=1))},
    }


def main():
    rows, _all_features, clinical_names, histo_names, labels = load_rows()
    clinical = matrix(rows, clinical_names)
    combined_names = clinical_names[:-1] + histo_names + [clinical_names[-1]]
    # Keep the file's original order for the combined model: 33 graded features, then age.
    original_order = [key for key in rows[0].keys() if key != "class"]
    if combined_names != original_order:
        combined_names = original_order
    combined = matrix(rows, combined_names)

    indexes = np.arange(len(rows))
    train_index, test_index = train_test_split(
        indexes, test_size=0.2, random_state=42, stratify=labels
    )
    train_index = np.sort(train_index)
    test_index = np.sort(test_index)
    if len(train_index) != 292 or len(test_index) != 74:
        raise SystemExit(f"Unexpected split sizes {len(train_index)} {len(test_index)}")
    if set(train_index).intersection(test_index):
        raise SystemExit("Train and test indexes overlap")

    stored = json.loads(RESULTS_PATH.read_text())
    clinical_fit = fit_model(clinical[train_index], labels[train_index])
    combined_fit = fit_model(combined[train_index], labels[train_index])

    def pack(names, fitted):
        payload = {key: value for key, value in fitted.items() if key != "pipeline"}
        payload["features"] = names
        return payload

    controls = []
    for name in original_order:
        group = "clinical" if name in clinical_names else "histopathological"
        values = allowed_values(rows, name)
        column = [row[name] for row in rows]
        training_values = [column[index] for index in train_index if column[index] is not None]
        median = float(np.median(np.asarray(training_values, dtype=float)))
        controls.append(
            {
                "name": name,
                "group": group,
                "values": values,
                "initial": int(nearest(median, values)),
                "trainingMedian": median,
            }
        )

    model = {
        "role": "Interactive demonstration fit. Separate from the verified scores in model-results.json.",
        "dataset": "UCI Dermatology",
        "sourceFile": "dermatology.json",
        "fitOn": "training split only",
        "records": 366,
        "trainingRecords": 292,
        "testRecords": 74,
        "randomSeed": 42,
        "split": "stratified 80/20",
        "algorithm": {
            "type": "multinomial logistic regression",
            "regularization": "L2",
            "C": 1,
            "solver": "lbfgs",
            "maxIter": 5000,
        },
        "preprocessing": {
            "imputation": "median of each feature on the training rows",
            "standardization": "subtract the training mean and divide by the training standard deviation, after imputation",
            "categoricalEncoding": "No extra encoding. Every predictor is already an integer. Family history is already 0 or 1. The 0–3 grades stay numbers so the models keep 12 and 34 predictors.",
        },
        "classes": [1, 2, 3, 4, 5, 6],
        "classNames": [CLASS_NAMES[class_id] for class_id in range(1, 7)],
        "controls": controls,
        "clinical": pack(clinical_names, clinical_fit),
        "combined": pack(combined_names, combined_fit),
    }
    MODEL_PATH.write_text(json.dumps(model, indent=2) + "\n")

    cases = []
    for index in range(len(rows)):
        clinical_proba = clinical_fit["pipeline"].predict_proba(clinical[index : index + 1])[0]
        combined_proba = combined_fit["pipeline"].predict_proba(combined[index : index + 1])[0]
        cases.append(
            {
                "index": index,
                "split": "train" if index in set(train_index.tolist()) else "test",
                "class": int(labels[index]),
                "clinical": [float(value) for value in clinical_proba],
                "combined": [float(value) for value in combined_proba],
            }
        )

    initial = {control["name"]: control["initial"] for control in controls}
    initial_clinical = np.array([[initial[name] for name in clinical_names]], dtype=float)
    initial_combined = np.array([[initial[name] for name in combined_names]], dtype=float)
    changed = dict(initial)
    changed["erythema"] = 0 if initial["erythema"] != 0 else 3
    changed_histo = dict(changed)
    changed_histo["band-like_infiltrate"] = 0 if initial["band-like_infiltrate"] != 0 else 3
    changed_clinical = np.array([[changed[name] for name in clinical_names]], dtype=float)
    changed_combined = np.array([[changed_histo[name] for name in combined_names]], dtype=float)
    counterfactuals = {
        "initial": {
            "values": initial,
            "clinical": [float(value) for value in clinical_fit["pipeline"].predict_proba(initial_clinical)[0]],
            "combined": [float(value) for value in combined_fit["pipeline"].predict_proba(initial_combined)[0]],
        },
        "erythemaChanged": {
            "values": changed,
            "clinical": [float(value) for value in clinical_fit["pipeline"].predict_proba(changed_clinical)[0]],
            "combined": [float(value) for value in combined_fit["pipeline"].predict_proba(np.array([[changed[name] for name in combined_names]], dtype=float))[0]],
        },
        "histoChanged": {
            "values": changed_histo,
            "clinical": [float(value) for value in clinical_fit["pipeline"].predict_proba(changed_clinical)[0]],
            "combined": [float(value) for value in combined_fit["pipeline"].predict_proba(changed_combined)[0]],
        },
    }
    REFERENCE_PATH.write_text(
        json.dumps(
            {
                "trainCount": int(len(train_index)),
                "testCount": int(len(test_index)),
                "testClassCounts": {
                    str(class_id): int(np.sum(labels[test_index] == class_id)) for class_id in range(1, 7)
                },
                "cases": cases,
                "counterfactuals": counterfactuals,
            }
        )
        + "\n"
    )

    print("sklearn classes clinical", clinical_fit["classes"], "iterations", clinical_fit["iterations"])
    print("sklearn classes combined", combined_fit["classes"], "iterations", combined_fit["iterations"])
    print("test class counts", {class_id: int(np.sum(labels[test_index] == class_id)) for class_id in range(1, 7)})
    print("train class counts", {class_id: int(np.sum(labels[train_index] == class_id)) for class_id in range(1, 7)})

    for name, fitted, features in (
        ("clinical", clinical_fit, clinical),
        ("combined", combined_fit, combined),
    ):
        test_metrics = rounded_metrics(fitted["pipeline"], features[test_index], labels[test_index])
        stored_metrics = stored["testResults"][name]
        print(name, "test", {key: round(value, 7) for key, value in test_metrics.items()})
        print(name, "stored", stored_metrics)
        gaps = {key: abs(test_metrics[key] - stored_metrics[key]) for key in test_metrics}
        print(name, "test gaps", gaps)
        cv = cv_means(features[train_index], labels[train_index])
        print(name, "cv", cv)
        stored_cv = stored["crossValidationResults"][name]
        cv_gaps = {
            key: {
                "mean": abs(cv[key]["mean"] - stored_cv[key]["mean"]),
                "sd": abs(cv[key]["sd"] - stored_cv[key]["sd"]),
            }
            for key in cv
        }
        print(name, "cv gaps", cv_gaps)

    print("wrote", MODEL_PATH)
    print("wrote", REFERENCE_PATH)


if __name__ == "__main__":
    main()
