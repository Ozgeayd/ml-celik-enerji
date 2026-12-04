import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import RANDOM_STATE, TEST_SIZE, FIG_DIR
from ortak import load_data, make_preprocessor, FEATURES, TARGET_REG

pd.set_option("display.width", 200)

df = load_data()
X, y = df[FEATURES], df[TARGET_REG]
print("Hedef min:", y.min(), "| sıfır olan gözlem sayısı:", (y == 0).sum(), "-> MAPE kullanılmıyor")

# 1) Aynı ilke: ÖNCE böl, aynı seed ve test oranı
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def pipe(model):
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


# 2) Ridge için ayar seçimi — yalnız eğitimde CV
ridge_search = GridSearchCV(pipe(Ridge()), {"model__alpha": [0.1, 1, 10, 100]},
                            scoring="neg_root_mean_squared_error", cv=cv)
ridge_search.fit(X_train, y_train)
print("Seçilen Ridge alpha:", ridge_search.best_params_)

models = {
    "Baseline": pipe(DummyRegressor(strategy="mean")),
    "Ridge": ridge_search.best_estimator_,
    "RandomForest": pipe(RandomForestRegressor(n_estimators=200,
                                               random_state=RANDOM_STATE, n_jobs=-1)),
}


def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": np.sqrt(mse), "R2": r2_score(y_true, y_pred)}


rows = []
fig, axes = plt.subplots(1, len(models), figsize=(15, 4.5))
for ax, (name, model) in zip(axes, models.items()):
    cv_rmse = -cross_val_score(model, X_train, y_train, cv=cv,
                               scoring="neg_root_mean_squared_error").mean()
    model.fit(X_train, y_train)
    m_tr = metrics(y_train, model.predict(X_train))
    pred_te = model.predict(X_test)
    m_te = metrics(y_test, pred_te)

    # Tablo hücreleri: "eğitim / test"
    row = {"Model": name, "CV_RMSE": f"{cv_rmse:.2f}"}
    for k in ["MAE", "MSE", "RMSE"]:
        row[k] = f"{m_tr[k]:.2f} / {m_te[k]:.2f}"
    row["R2"] = f"{m_tr['R2']:.3f} / {m_te['R2']:.3f}"
    rows.append(row)

    # Gerçek-tahmin grafiği (kırmızı çizgi = kusursuz tahmin)
    ax.scatter(y_test, pred_te, s=3, alpha=0.3)
    ax.plot([0, y.max()], [0, y.max()], "r--", lw=1)
    ax.set_title(f"{name} (test R² = {m_te['R2']:.3f})")
    ax.set_xlabel("Gerçek Usage_kWh"); ax.set_ylabel("Tahmin")

plt.tight_layout(); plt.savefig(FIG_DIR / "reg_gercek_tahmin.png"); plt.close()

print("\n===== SONUÇ TABLOSU (eğitim / test) =====")
print(pd.DataFrame(rows).to_string(index=False))