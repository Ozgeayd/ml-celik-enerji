import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from config import DATA_PATH

TARGET_CLF = "Load_Type"
TARGET_REG = "Usage_kWh"

# X'te OLMAYANLAR ve nedenleri:
#  - Usage_kWh  : regresyon hedefi
#  - CO2(tCO2)  : tüketimden hesaplanıyor (korelasyon 0.988)
#  - Lagging/Leading_Current_Power_Factor : PF = P / sqrt(P^2 + Q^2) formülüyle
#    tüketimden türetiliyor -> formülle Usage_kWh birebir geri hesaplanabiliyor
NUM_FEATURES = ["Lagging_Current_Reactive.Power_kVarh",
                "Leading_Current_Reactive_Power_kVarh",
                "NSM", "month"]
CAT_FEATURES = ["WeekStatus", "Day_of_week"]
FEATURES = NUM_FEATURES + CAT_FEATURES


def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df["month"] = df["date"].dt.month
    df["kis_donemi"] = df["month"].isin([11, 12, 1, 2]).astype(int)  # tarife kış kalıbı
    return df


def make_preprocessor():
    # Ölçekleme ve one-hot burada TANIMLANIR ama fit EDİLMEZ;
    # fit işlemi pipeline içinde yalnız eğitim verisiyle yapılır
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])