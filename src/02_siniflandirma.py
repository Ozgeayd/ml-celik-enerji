import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_validate, GridSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, classification_report, ConfusionMatrixDisplay

from config import RANDOM_STATE, TEST_SIZE, FIG_DIR
from ortak import load_data, make_preprocessor, FEATURES, TARGET_CLF

pd.set_option("display.width", 200)
LABELS = ["Light_Load", "Medium_Load", "Maximum_Load"]

df = load_data()
X, y = df[FEATURES], df[TARGET_CLF]

# 1) ÖNCE BÖL — stratify ile sınıf oranları eğitim ve testte aynı kalır
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def pipe(model):
    # Ön işleme pipeline içinde: her CV katında yalnız o katın eğitim kısmından fit edilir
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


# 2) ANN mimari/hiperparametre denemesi — YALNIZ eğitim kümesinde CV
ann_search = GridSearchCV(
    pipe(MLPClassifier(max_iter=500, early_stopping=True, random_state=RANDOM_STATE)),
    param_grid={"model__hidden_layer_sizes": [(8,), (32,), (64, 32)],
                "model__alpha": [1e-4, 1e-2]},
    scoring="f1_macro", cv=cv, return_train_score=True, n_jobs=-1)
ann_search.fit(X_train, y_train)

res = pd.DataFrame(ann_search.cv_results_)[[
    "param_model__hidden_layer_sizes", "param_model__alpha",
    "mean_train_score", "mean_test_score"]]
res.columns = ["katmanlar", "alpha", "CV_egitim_F1", "CV_dogrulama_F1"]
print("ANN denemesi (macro-F1):\n", res.round(4).to_string(index=False))
print("Seçilen ANN:", ann_search.best_params_)

# 3) Modelleri karşılaştır
models = {
    "Baseline": pipe(DummyClassifier(strategy="most_frequent")),
    "RandomForest": pipe(RandomForestClassifier(n_estimators=200,
                                                random_state=RANDOM_STATE, n_jobs=-1)),
    "ANN": ann_search.best_estimator_,
}

rows = []
for name, model in models.items():
    cv_f1 = cross_validate(model, X_train, y_train, cv=cv,
                           scoring="f1_macro")["test_score"].mean()
    model.fit(X_train, y_train)
    pred_tr, pred_te = model.predict(X_train), model.predict(X_test)
    rows.append([name, cv_f1,
                 f1_score(y_train, pred_tr, average="macro"),
                 f1_score(y_test, pred_te, average="macro")])

    # 4) Test kümesi — son değerlendirme
    print(f"\n===== {name} — TEST =====")
    print(classification_report(y_test, pred_te, labels=LABELS, digits=3, zero_division=0))
    ConfusionMatrixDisplay.from_predictions(y_test, pred_te, labels=LABELS,
                                            xticks_rotation=20)
    plt.title(f"Karmaşıklık matrisi — {name}")
    plt.tight_layout(); plt.savefig(FIG_DIR / f"clf_cm_{name}.png"); plt.close()

table = pd.DataFrame(rows, columns=["Model", "CV_F1", "Egitim_F1", "Test_F1"])
print("\n===== SONUÇ TABLOSU (macro-F1) =====")
print(table.round(4).to_string(index=False))