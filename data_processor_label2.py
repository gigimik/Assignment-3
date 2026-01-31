import ipaddress
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# =========================
# 1. Load original dataset
# =========================
df = pd.read_csv("Darknet.csv")

# =========================
# 2. Drop non-informative columns
# =========================
df = df.drop(columns=["Flow ID", "Timestamp"], errors="ignore")

# =========================
# 3. Convert IP addresses to integers
# =========================
df["Src IP"] = df["Src IP"].apply(lambda x: int(ipaddress.ip_address(x)))
df["Dst IP"] = df["Dst IP"].apply(lambda x: int(ipaddress.ip_address(x)))

# =========================
# 4. Encode Label2 (activity type)
# =========================
label2_encoder = LabelEncoder()
df["Label2"] = label2_encoder.fit_transform(df["Label2"].astype(str))

# Save mapping for report/reference
label2_mapping = pd.DataFrame({
    "Label2_Name": label2_encoder.classes_,
    "Label2_Encoded": range(len(label2_encoder.classes_))
})
label2_mapping.to_csv("label2_mapping.csv", index=False)

# =========================
# 5. Drop Label1 (not used here)
# =========================
df = df.drop(columns=["Label1"], errors="ignore")

# =========================
# 6. Save processed dataset
# =========================
df.to_csv("processed_label2.csv", index=False)

print("Saved: processed_label2.csv")
print("Saved: label2_mapping.csv")
