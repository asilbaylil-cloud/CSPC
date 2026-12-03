from ucimlrepo import fetch_ucirepo
import os

# download concrete dataset
concrete = fetch_ucirepo(id=165)

# separate features and target
X = concrete.data.features.copy()
y = concrete.data.targets

# rename columns
X.columns = [
    "cement", "slag", "ash", "water",
    "superplastic", "coarse_agg", "fine_agg", "age"
]

y = y.iloc[:, 0].rename("strength")

# сreate data folder
os.makedirs("data", exist_ok=True)

# save dataset
X.assign(strength=y).to_csv(
    "data/concrete.csv", index=False
)

print("Dataset downloaded and saved!")