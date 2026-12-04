import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_squared_error, f1_score

from config import RANDOM_STATE, TEST_SIZE
from ortak import load_data, NUM_FEATURES, CAT_FEATURES, TARGET_REG, TARGET_CLF

pd.set_option("display.width", 200)
df = load_data()

CO2 = "CO2(tCO2)"
PF = ["Lagging_Current_Power_Factor", "Leading_Current_Power_Factor"]
KIS = [c for c in NUM_FEATURES if c != "month"] + ["kis_donemi"]


def rf_pipe(num_cols, task="reg"):
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)])
    model = (RandomForestRegressor if task == "reg" else RandomForestClassifier)(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    return Pipeline([("prep", prep), ("model", model)])


def reg_scores(num_cols, tr, te):
    m = rf_pipe(num_cols, "reg")
    cols = num_cols + CAT_FEATURES
    m.fit(df.loc[tr, cols], df.loc[tr, TARGET_REG])
    p = m.predict(df.loc[te, cols])
    y = df.loc[te, TARGET_REG]
    return r2_score(y, p), mean_squared_error(y, p) ** 0.5


def clf_score(num_cols, tr, te):
    m = rf_pipe(num_cols, "clf")
    cols = num_cols + CAT_FEATURES
    m.fit(df.loc[tr, cols], df.loc[tr, TARGET_CLF])
    return f1_score(df.loc[te, TARGET_CLF], m.predict(df.loc[te, cols]), average="macro")


# ---------- Bölmeler ----------
# Rastgele: 02 ve 03'teki bölmelerle aynı satırlar (aynı seed + oran)
tr_idx, te_idx = train_test_split(df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE)
tr_c, te_c = train_test_split(df.index, test_size=TEST_SIZE, stratify=df[TARGET_CLF],
                              random_state=RANDOM_STATE)
# Zamansal: geçmişle eğit, geleceği test et (Kasım-Aralık ≈ %17)
tr_t = df.index[df["date"] < "2018-11-01"]
te_t = df.index[df["date"] >= "2018-11-01"]

# ============ DENEY A: türetilmiş değişken sızıntısı ============
senaryolar = {
    "Temiz (kullandığımız)": NUM_FEATURES,
    "+ CO2": NUM_FEATURES + [CO2],
    "+ Güç faktörleri": NUM_FEATURES + PF,
    "+ CO2 + Güç faktörleri": NUM_FEATURES + [CO2] + PF,
}
rows = []
for name, cols in senaryolar.items():
    r2, rmse = reg_scores(cols, tr_idx, te_idx)
    rows.append([name, r2, rmse])
print("===== DENEY A: Regresyon (RF), test sonuçları =====")
print(pd.DataFrame(rows, columns=["Özellik seti", "Test_R2", "Test_RMSE"]).round(4).to_string(index=False))

# ============ DENEY B: bölme yöntemi x özellik ============
print("\nArdışık iki ölçümün (15 dk arayla) tüketim korelasyonu:",
      round(df[TARGET_REG].autocorr(lag=1), 3))

rows = []
for name, cols, (r_tr, r_te, c_tr, c_te) in [
        ("Rastgele, month", NUM_FEATURES, (tr_idx, te_idx, tr_c, te_c)),
        ("Zamansal, month", NUM_FEATURES, (tr_t, te_t, tr_t, te_t)),
        ("Rastgele, kis_donemi", KIS, (tr_idx, te_idx, tr_c, te_c)),
        ("Zamansal, kis_donemi", KIS, (tr_t, te_t, tr_t, te_t))]:
    r2, rmse = reg_scores(cols, r_tr, r_te)
    f1 = clf_score(cols, c_tr, c_te)
    rows.append([name, len(r_tr), len(r_te), r2, rmse, f1])
print("\n===== DENEY B: Bölme yöntemi x özellik (RF) =====")
print(pd.DataFrame(rows, columns=["Senaryo", "n_egitim", "n_test", "Reg_R2", "Reg_RMSE",
                                  "Sinif_macroF1"]).round(4).to_string(index=False))