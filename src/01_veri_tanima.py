import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from config import DATA_PATH, FIG_DIR

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
DATA_PATH.parent.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# --- 1) Veriyi indir: 'original' tarih sütununu da içerir ---
ds = fetch_ucirepo(id=851)
df = ds.data.original.copy()
df["date"] = pd.to_datetime(df["date"], dayfirst=True)
df.to_csv(DATA_PATH, index=False)

num_cols = df.select_dtypes("number").columns.tolist()
cat_cols = df.select_dtypes(exclude=["number", "datetime"]).columns.tolist()

print("Boyut:", df.shape)
print("Tarih aralığı:", df["date"].min(), "->", df["date"].max())
print("Tekrarlanan satır:", df.duplicated().sum())
print("\nSayısal özet:\n", df[num_cols].describe().T.round(2))

# --- 2) Sınıf dağılımı (dengesiz mi?) ---
print("\nLoad_Type oranları:\n", df["Load_Type"].value_counts(normalize=True).round(3))

# --- 3) Aykırı değerler: IQR kuralı ile say ---
print("\nIQR'a göre aykırı değer sayısı:")
for c in num_cols:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    n = ((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum()
    print(f"  {c:40s} {n:6d}  (%{100 * n / len(df):.1f})")

# --- 4) CO2 ile tüketim ilişkisi (sızıntı kanıtı) ---
print("\nUsage_kWh - CO2 korelasyonu:", round(df["Usage_kWh"].corr(df["CO2(tCO2)"]), 4))

# --- 5) Grafikler ---
df["Load_Type"].value_counts().plot(kind="bar", title="Load_Type dağılımı")
plt.tight_layout(); plt.savefig(FIG_DIR / "01_sinif_dagilimi.png"); plt.close()

df["Usage_kWh"].plot(kind="hist", bins=50, title="Usage_kWh dağılımı")
plt.tight_layout(); plt.savefig(FIG_DIR / "02_usage_hist.png"); plt.close()

plt.scatter(df["Usage_kWh"], df["CO2(tCO2)"], s=2, alpha=0.3)
plt.xlabel("Usage_kWh"); plt.ylabel("CO2(tCO2)"); plt.title("Tüketim vs CO2")
plt.tight_layout(); plt.savefig(FIG_DIR / "03_usage_co2.png"); plt.close()

plt.figure(figsize=(8, 6))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Korelasyon matrisi")
plt.tight_layout(); plt.savefig(FIG_DIR / "04_korelasyon.png"); plt.close()

df.boxplot(column="Usage_kWh", by="Load_Type")
plt.suptitle(""); plt.title("Yük tipine göre tüketim")
plt.tight_layout(); plt.savefig(FIG_DIR / "05_usage_by_load.png"); plt.close()

print("\nGrafikler kaydedildi:", FIG_DIR)