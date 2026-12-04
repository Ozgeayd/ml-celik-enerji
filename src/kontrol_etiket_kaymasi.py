from ortak import load_data

df = load_data()
df["saat"] = (df["NSM"] // 3600).astype(int)
hafta_ici = df[df["WeekStatus"] == "Weekday"]
kisalt = {"Light_Load": "L", "Medium_Load": "M", "Maximum_Load": "X"}

print("Her ay için, hafta içi her saatte en sık görülen yük tipi")
print("       saat: 000000000011111111112222")
print("             012345678901234567890123")
for ay in range(1, 13):
    s = (hafta_ici[hafta_ici["month"] == ay]
         .groupby("saat")["Load_Type"]
         .agg(lambda x: x.value_counts().index[0]))
    print(f"  ay {ay:2d}:    " + "".join(s.map(kisalt)))