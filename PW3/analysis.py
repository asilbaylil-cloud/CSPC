
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import shapiro, mannwhitneyu, spearmanr

# load the heart disease dataset
df = pd.read_csv("PW3/heart.csv")

# display the size of the dataset
print("Dataset shape:", df.shape)

# display the first five rows
print(df.head())

# select the four continuous variables
continuous_columns = ["age", "chol", "trestbps", "thalach"]

continuous_data = df[continuous_columns]

# display summary statistics
print(continuous_data.describe())

# plot distributions of the four variables
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for column, ax in zip(continuous_columns, axes.flatten()):
    ax.hist(continuous_data[column], bins=15, edgecolor="black")
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("PW3/distributions.png")
plt.show()


# check normality using the Shapiro-Wilk test
print("\nNormality tests:")

for column in continuous_columns:
    statistic, p_value = shapiro(continuous_data[column])

    print(f"\n{column}:")
    print("W statistic:", statistic)
    print("p-value:", p_value)

    if p_value > 0.05:
        print("Approximately normal")
    else:
        print("Not normally distributed")

# compare maximum heart rate between two groups

disease = df[df["target"] == 1]["thalach"]
healthy = df[df["target"] == 0]["thalach"]

print("\nHeart rate comparison:")
print("Disease group mean:", disease.mean())
print("Healthy group mean:", healthy.mean())

# Mann-Whitney U test
u_statistic, p_value = mannwhitneyu(
    disease, healthy, alternative="two-sided"
)

print("U statistic:", u_statistic)
print("p-value:", p_value)

if p_value < 0.05:
    print("There is a significant difference between the groups.")
else:
    print("There is no significant difference between the groups.")

# calculate the standard error of the mean
disease_sem = disease.sem()
healthy_sem = healthy.sem()

print("\nUncertainty of the mean:")
print("Disease SEM:", disease_sem)
print("Healthy SEM:", healthy_sem)

# plot means with error bars
means = [disease.mean(), healthy.mean()]
errors = [disease_sem, healthy_sem]
groups = ["Disease", "Healthy"]

plt.figure(figsize=(7, 5))
plt.bar(groups, means, yerr=errors, capsize=8, edgecolor="black")
plt.ylabel("Maximum heart rate (thalach)")
plt.title("Mean maximum heart rate with SEM")
plt.savefig("PW3/heart_rate_comparison.png")
plt.show()


# investigate the relationship between age and thalach

correlation, p_value = spearmanr(df["age"], df["thalach"])

print("\nAge and maximum heart rate correlation:")
print("Spearman correlation:", correlation)
print("p-value:", p_value)

# scatter plot
plt.figure(figsize=(7, 5))
plt.scatter(df["age"], df["thalach"], alpha=0.7)
plt.xlabel("Age")
plt.ylabel("Maximum heart rate (thalach)")
plt.title("Age vs Maximum Heart Rate")
plt.savefig("PW3/age_thalach.png")
plt.show()


# task 6: the naive analysis

# load the chemical exposure dataset
chem_df = pd.read_csv("PW3/chemicals_cancer.csv")

# display dataset information
print("\nChemical exposure dataset:")
print("Dataset shape:", chem_df.shape)
print(chem_df.head())

# display column names
print("Columns:", chem_df.columns.tolist())


# task 6: the naive analysis

# calculate correlations with malignancy
benzene_corr, benzene_p = spearmanr(
    chem_df["benzene"], chem_df["malignancy"]
)

cadmium_corr, cadmium_p = spearmanr(
    chem_df["cadmium"], chem_df["malignancy"]
)

print("\nNaive analysis:")

print("Benzene correlation:", benzene_corr)
print("Benzene p-value:", benzene_p)

print("Cadmium correlation:", cadmium_corr)
print("Cadmium p-value:", cadmium_p)


# task 7: Look again - control for pollution index

# restrict the dataset to patients with similar pollution levels
filtered_df = chem_df[
    (chem_df["pollution_index"] > 40) &
    (chem_df["pollution_index"] < 60)
]

print("\nFiltered dataset:")
print("Number of patients:", len(filtered_df))

# recalculate correlations within the restricted group
benzene_filtered_corr, benzene_filtered_p = spearmanr(
    filtered_df["benzene"],
    filtered_df["malignancy"]
)

cadmium_filtered_corr, cadmium_filtered_p = spearmanr(
    filtered_df["cadmium"],
    filtered_df["malignancy"]
)

print("\nCorrelations after controlling for pollution:")

print("Benzene correlation:", benzene_filtered_corr)
print("Benzene p-value:", benzene_filtered_p)

print("Cadmium correlation:", cadmium_filtered_corr)
print("Cadmium p-value:", cadmium_filtered_p)
