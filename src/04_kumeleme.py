import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from config import RANDOM_STATE, FIG_DIR
from ortak import load_data

pd.set_option("display.max_columns", 20)
df = load_data()
print("WeekStatus değerleri:", df["WeekStatus"].unique())

# --- Özellikler: hedefler (Load_Type, Usage_kWh) KULLANILMIYOR ---
df["saat"] = df["NSM"] / 3600
df["saat_sin"] = np.sin(2 * np.pi * df["saat"] / 24)   # 23:45 ile 00:00 yan yana olsun
df["saat_cos"] = np.cos(2 * np.pi * df["saat"] / 24)
df["hafta_sonu"] = (df["WeekStatus"] == "Weekend").astype(int)

CLUSTER_FEATURES = ["Lagging_Current_Reactive.Power_kVarh",
                    "Leading_Current_Reactive_Power_kVarh",
                    "saat_sin", "saat_cos", "hafta_sonu"]

# Uzaklık temelli -> ölçekleme şart (yoksa kVarh değerleri saati ezer)
Xs = StandardScaler().fit_transform(df[CLUSTER_FEATURES])

# --- k seçimi: dirsek + silhouette ---
ks = list(range(2, 11))
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(Xs, km.labels_, sample_size=5000, random_state=RANDOM_STATE))
    print(f"k={k:2d}  inertia={km.inertia_:10.0f}  silhouette={sil[-1]:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ks, inertia, "o-"); ax[0].set_title("Dirsek yöntemi"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia")
ax[1].plot(ks, sil, "o-"); ax[1].set_title("Silhouette skoru"); ax[1].set_xlabel("k")
plt.tight_layout(); plt.savefig(FIG_DIR / "kume_k_secimi.png"); plt.close()

K = 4   # dirsek k=3-4'te, silhouette k=4'te yerel tepe; yorumlanabilirlik
print("\nSeçilen k:", K)
km = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE).fit(Xs)
df["kume"] = km.labels_

# --- Yorumlama: hedeflere SADECE kümeleri anlamak için bakıyoruz ---
profil = df.groupby("kume").agg(
    adet=("NSM", "size"),
    hafta_sonu_orani=("hafta_sonu", "mean"),
    ort_lagging_kVarh=("Lagging_Current_Reactive.Power_kVarh", "mean"),
    ort_leading_kVarh=("Leading_Current_Reactive_Power_kVarh", "mean"),
    ort_tuketim_kWh=("Usage_kWh", "mean"),
)
print("\nKüme profilleri:\n", profil.round(2))

dilim = pd.cut(df["saat"], [0, 6, 12, 18, 24], right=False,
               labels=["00-06", "06-12", "12-18", "18-24"])
print("\nKümelerin saat dilimi dağılımı (satır = %100):\n",
      pd.crosstab(df["kume"], dilim, normalize="index").round(2))
print("\nKümelerin yük tipi dağılımı (satır = %100):\n",
      pd.crosstab(df["kume"], df["Load_Type"], normalize="index").round(2))

# --- Görsel: saat vs lagging reaktif güç, renk = küme ---
ornek = df.sample(5000, random_state=RANDOM_STATE)
plt.figure(figsize=(8, 5))
sc = plt.scatter(ornek["saat"], ornek["Lagging_Current_Reactive.Power_kVarh"],
                 c=ornek["kume"], cmap="tab10", s=4, alpha=0.6)
plt.colorbar(sc, label="küme")
plt.xlabel("Günün saati"); plt.ylabel("Lagging reaktif güç (kVarh)")
plt.title(f"K-Means kümeleri (k = {K})")
plt.tight_layout(); plt.savefig(FIG_DIR / "kume_dagilim.png"); plt.close()