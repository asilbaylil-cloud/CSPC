import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# B1 - Load and hide labels

from sklearn.datasets import load_wine

wine = load_wine(as_frame=True)

X = wine.data
cultivar = wine.target

print(wine.DESCR)
print("\nDataset information:")
print(X.describe())

# summary of numerical ranges and standard deviations

summary = X.describe().T

summary["range"] = summary["max"] - summary["min"]

print("\nRanges:")
print(summary["range"].sort_values(ascending=False))

print("\nStandard deviations:")
print(summary["std"].sort_values(ascending=False))


# B2 - PCA on raw data

pca_raw = PCA()

pca_raw.fit(X)

# explained variance of PC1
print("\nPC1 explained variance ratio:")
print(pca_raw.explained_variance_ratio_[0])

# PC1 loadings
loadings_raw = pd.Series(
    pca_raw.components_[0],
    index=X.columns
)

print("\nPC1 loadings (sorted):")
print(loadings_raw.reindex(
    loadings_raw.abs().sort_values(ascending=False).index
))

# B3 - Scale, then PCA again

scaler = StandardScaler()

Z = scaler.fit_transform(X)

print("\nScaled data check:")
print("Means:", Z.mean(axis=0))
print("Standard deviations:", Z.std(axis=0))

pca_scaled = PCA()

pca_scaled.fit(Z)

# explained variance ratios
ratios = pca_scaled.explained_variance_ratio_

print("\nExplained variance ratios:")
print(ratios)

# cumulative explained variance
cumulative = ratios.cumsum()

print("\nCumulative explained variance:")
print(cumulative)

# scree plot
plt.figure(figsize=(8, 5))

plt.bar(range(1, len(ratios) + 1), ratios)
plt.plot(range(1, len(cumulative) + 1), cumulative, marker="o")

plt.axhline(y=0.9, linestyle="--")

plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("PCA Scree Plot - Scaled Data")

plt.show()

# PC1 and PC2 loadings

loadings = pd.DataFrame(
    pca_scaled.components_[:2].T,
    index=X.columns,
    columns=["PC1", "PC2"]
)

print("\nPC1 loadings:")
print(loadings["PC1"].sort_values(
    key=abs, ascending=False
))

print("\nPC2 loadings:")
print(loadings["PC2"].sort_values(
    key=abs, ascending=False
))

# transform wines into PCA coordinates

scores = pca_scaled.transform(Z)

plt.figure(figsize=(8, 6))

plt.scatter(scores[:, 0], scores[:, 1], alpha=0.7)

# B4 - K-Means

# test different random states
print("\nK-Means with different random states:")

for seed in range(8):
    km = KMeans(
        n_clusters=3,
        init="k-means++",
        n_init=1,
        max_iter=300,
        random_state=seed
    )

    km.fit(Z)

    print("Random state:", seed, "Inertia:", km.inertia_)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Wine Samples on PC1-PC2 Plane")

plt.show()
print("\nK-Means with n_init=10:")

km = KMeans(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=0
)

km.fit(Z)

print("Inertia with n_init=10:", km.inertia_)

# elbow method

inertias = []

for k in range(1, 11):
    km = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        max_iter=300,
        random_state=0
    )

    km.fit(Z)
    inertias.append(km.inertia_)

    print("K:", k, "Inertia:", km.inertia_)

# plot elbow curve

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertias, marker="o")

plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")

plt.show()
# b5 - What are the clusters?

# fit final K-Means model
km = KMeans(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=0
)

km.fit(Z)

# count wines in each cluster
print("\nCluster sizes:")
print(pd.Series(km.labels_).value_counts().sort_index())

# convert cluster centers back to original units
centers = scaler.inverse_transform(km.cluster_centers_)

centers_df = pd.DataFrame(
    centers,
    columns=X.columns
)

print("\nCluster centers in original units:")
print(centers_df.round(2))


# B6 - The reveal

from sklearn.cluster import KMeans
from pathlib import Path

# K-Means on scaled data
labels_scaled = km.labels_

table_scaled = pd.crosstab(cultivar, labels_scaled)

agreement_scaled = table_scaled.max(axis=0).sum() / len(cultivar)

print("\nCrosstab - Scaled data:")
print(table_scaled)
print("Agreement:", agreement_scaled)


# K-Means on raw data
km_raw = KMeans(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=0
)

km_raw.fit(X)

table_raw = pd.crosstab(cultivar, km_raw.labels_)

agreement_raw = table_raw.max(axis=0).sum() / len(cultivar)

print("\nCrosstab - Raw data:")
print(table_raw)
print("Agreement:", agreement_raw)


# K-Means on the first two principal components
km_pca = KMeans(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=0
)

km_pca.fit(scores[:, :2])

table_pca = pd.crosstab(cultivar, km_pca.labels_)

agreement_pca = table_pca.max(axis=0).sum() / len(cultivar)

print("\nCrosstab - First two PCs:")
print(table_pca)
print("Agreement:", agreement_pca)


# create agreement comparison table
agreement_table = pd.DataFrame({
    "Method": [
        "Scaled data",
        "Raw data",
        "First two PCs"
    ],
    "Agreement": [
        agreement_scaled,
        agreement_raw,
        agreement_pca
    ]
})

print("\nFinal agreement comparison:")
print(agreement_table)


# save results
output_dir = Path(__file__).parent / "results"
output_dir.mkdir(exist_ok=True)

agreement_table.to_csv(
    output_dir / "B_agreement.csv",
    index=False
)

print("\nAgreement table saved successfully!")
