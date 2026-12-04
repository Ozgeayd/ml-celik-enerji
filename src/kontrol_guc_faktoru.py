import numpy as np
from ortak import load_data

df = load_data()
pf = df["Lagging_Current_Power_Factor"] / 100
q = df["Lagging_Current_Reactive.Power_kVarh"]

# PF = 1 iken formül tanımsız (sıfıra bölme), o satırları dışarıda bırak
mask = (pf > 0) & (pf < 0.99)
p_hesap = q[mask] * pf[mask] / np.sqrt(1 - pf[mask] ** 2)
p_gercek = df.loc[mask, "Usage_kWh"]

print("Kontrol edilen satır:", mask.sum())
print("Hesaplanan P ile gerçek Usage_kWh korelasyonu:", round(np.corrcoef(p_hesap, p_gercek)[0, 1], 4))
print("Mutlak fark özeti:\n", (p_hesap - p_gercek).abs().describe().round(3))