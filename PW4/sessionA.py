import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from ucimlrepo import fetch_ucirepo
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
# download the concrete dataset
concrete = fetch_ucirepo(id=165)

# separate features and target
X = concrete.data.features
y = concrete.data.targets

# print dataset information
print(concrete.metadata)
print(concrete.variables)


import pandas as pd
import matplotlib.pyplot as plt

# load the dataset
df = pd.read_csv("data/concrete.csv")

# count duplicate rows
print("Duplicate rows:", df.duplicated().sum())

# count missing values
print("\nMissing values:")
print(df.isna().sum())

# remove duplicates
df = df.drop_duplicates().reset_index(drop=True)

# rebuild X and y
X = df.drop(columns=["strength"])
y = df["strength"]

# descriptive statistics
print("\nDataset description:")
print(df.describe())

# plot strength against cement
plt.figure()
plt.scatter(df["cement"], df["strength"])
plt.xlabel("Cement")
plt.ylabel("Concrete strength (MPa)")
plt.title("Strength vs Cement")
plt.show()

# plot strength against age
plt.figure()
plt.scatter(df["age"], df["strength"])
plt.xlabel("Age (days)")
plt.ylabel("Concrete strength (MPa)")
plt.title("Strength vs Age")
plt.show()

# check duplicates
print("Duplicates:", df.duplicated().sum())

# remove duplicates
df = df.drop_duplicates().reset_index(drop=True)

# check missing values
print("Missing values:")
print(df.isna().sum())

# rebuild X and y
X = df.drop(columns=["strength"])
y = df["strength"]

# descriptive statistics
print("\nDataset description:")
print(df.describe())

# A3 - split the data

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining set size:", X_train.shape)
print("Testing set size:", X_test.shape)

# A4 - Linear regression

# create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# calculate metrics
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

# adjusted R2
n = X_train.shape[0]
p = X_train.shape[1]

adjusted_r2 = 1 - (1 - train_r2) * (n - 1) / (n - p - 1)

# print results
print("\nLinear Regression Results:")
print("Train RMSE:", train_rmse)
print("Test RMSE:", test_rmse)
print("Train MAE:", train_mae)
print("Test MAE:", test_mae)
print("Train R2:", train_r2)
print("Test R2:", test_r2)
print("Adjusted R2:", adjusted_r2)

# regression equation
print("\nRegression coefficients:")
print("Intercept:", model.intercept_)

for name, coef in zip(X.columns, model.coef_):
    print(name, ":", coef)

# residual plot
residuals = y_test - y_test_pred

plt.figure()
plt.scatter(X_test["age"], residuals)
plt.xscale("log")
plt.xlabel("Age (days)")
plt.ylabel("Residuals (MPa)")
plt.title("Residuals vs Age")
plt.axhline(y=0)
plt.show()

# A5 - Polynomial Regression

degrees = [1, 2, 3, 4]

results = []

for degree in degrees:

    poly = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )

    poly.fit(X_train, y_train)

    y_train_pred = poly.predict(X_train)
    y_test_pred = poly.predict(X_test)

    p = poly[0].n_output_features_
    n = len(y_train)

    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    adjusted_r2 = 1 - (1 - train_r2) * (n - 1) / (n - p - 1)

    results.append({
        "Degree": degree,
        "Features": p,
        "Train RMSE": train_rmse,
        "Test RMSE": test_rmse,
        "Train R2": train_r2,
        "Adjusted R2": adjusted_r2,
        "Test R2": test_r2
    })

results_df = pd.DataFrame(results)

print("\nPolynomial Regression Results:")
print(results_df)

# A6 - Classification

# create binary target
y_class = (df["strength"] >= 40).astype(int)

# split the data
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X, y_class, test_size=0.2,
    random_state=42, stratify=y_class
)

# print class proportions
print("\nClass proportions:")
print(y_class.value_counts(normalize=True))

print("\nTraining size:", Xc_train.shape)
print("Testing size:", Xc_test.shape)

# A6 - KNN classification

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K_values = [1, 3, 5, 7, 15, 25, 51, 101]

knn_train = []
knn_test = []

for k in K_values:

    knn = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )

    knn.fit(Xc_train, yc_train)

    train_acc = knn.score(Xc_train, yc_train)
    test_acc = knn.score(Xc_test, yc_test)

    knn_train.append(train_acc)
    knn_test.append(test_acc)

    print("K:", k)
    print("Train accuracy:", train_acc)
    print("Test accuracy:", test_acc)

plt.figure()

plt.plot(K_values, knn_train, marker="o", label="Train")
plt.plot(K_values, knn_test, marker="o", label="Test")

plt.xscale("log")
plt.xlabel("K")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy vs K")
plt.legend()
plt.show()   

# Decision Tree Classification

depths = [1, 2, 3, 4, 5, 6, 8, None]

tree_train = []
tree_test = []

for depth in depths:

    tree = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=depth,
        min_samples_leaf=1,
        random_state=0
    )

    tree.fit(Xc_train, yc_train)

    train_acc = tree.score(Xc_train, yc_train)
    test_acc = tree.score(Xc_test, yc_test)

    tree_train.append(train_acc)
    tree_test.append(test_acc)

    print("Depth:", depth)
    print("Train accuracy:", train_acc)
    print("Test accuracy:", test_acc)
plt.figure()

x_labels = ["1", "2", "3", "4", "5", "6", "8", "None"]

plt.plot(x_labels, tree_train, marker="o", label="Train")
plt.plot(x_labels, tree_test, marker="o", label="Test")

plt.xlabel("Maximum depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree Accuracy vs Depth")
plt.legend()
plt.show()
# A7 - The metrics that matter

# choose the best KNN model
best_knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=7)
)

best_knn.fit(Xc_train, yc_train)
knn_pred = best_knn.predict(Xc_test)

# choose the decision tree
best_tree = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=None,
    min_samples_leaf=1,
    random_state=0
)

best_tree.fit(Xc_train, yc_train)
tree_pred = best_tree.predict(Xc_test)

# calculate metrics
metrics_rows = []
for name, model_pred in [
    ("KNN", knn_pred),
    ("Decision Tree", tree_pred)
]:

    tn, fp, fn, tp = confusion_matrix(
        yc_test, model_pred
    ).ravel()

    print("\n", name)
    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)
    print("TN:", tn)

    print("Accuracy:", accuracy_score(yc_test, model_pred))
    print("Precision:", precision_score(yc_test, model_pred))
    print("Recall:", recall_score(yc_test, model_pred))
    print("F1:", f1_score(yc_test, model_pred))
    metrics_rows.append({
        "Model": name,
        "Threshold": "default",
        "Accuracy": accuracy_score(yc_test, model_pred),
        "Precision": precision_score(yc_test, model_pred),
        "Recall": recall_score(yc_test, model_pred),
        "F1": f1_score(yc_test, model_pred)
    })

# test different thresholds for Decision Tree

y_proba = tree.predict_proba(Xc_test)[:, 1]

for threshold in [0.3, 0.5, 0.7, 0.9]:
    y_threshold = (y_proba >= threshold).astype(int)

    print("\nThreshold:", threshold)
    print("Precision:", precision_score(yc_test, y_threshold))
    print("Recall:", recall_score(yc_test, y_threshold))
    metrics_rows.append({
        "Model": "Decision Tree",
        "Threshold": threshold,
        "Accuracy": accuracy_score(yc_test, y_threshold),
        "Precision": precision_score(yc_test, y_threshold),
        "Recall": recall_score(yc_test, y_threshold),
        "F1": f1_score(yc_test, y_threshold)
    })
    print("F1:", f1_score(yc_test, y_threshold))

# A8 - Feature importance
# save metrics for Snakemake
metrics_df = pd.DataFrame(metrics_rows)

metrics_df.to_csv("results/A_metrics.csv", index=False)

print("\nMetrics saved successfully!")

# raw coefficients
print("\nRaw coefficients:")
for name, coef in zip(X.columns, model.coef_):
    print(name, ":", coef)

# standardized coefficients
standard_model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

standard_model.fit(X_train, y_train)

print("\nStandardized coefficients:")
for name, coef in zip(X.columns, standard_model[-1].coef_):
    print(name, ":", coef)

# decision tree feature importance
print("\nDecision Tree feature importance:")
for name, importance in zip(X.columns, tree.feature_importances_):
    print(name, ":", importance)

# permutation importance

print("\nPermutation Importance - KNN:")

knn_importance = permutation_importance(
    knn,
    Xc_test,
    yc_test,
    scoring="f1",
    n_repeats=20,
    random_state=0
)

for name, importance in zip(X.columns, knn_importance.importances_mean):
    print(name, ":", importance)


print("\nPermutation Importance - Decision Tree:")

tree_importance = permutation_importance(
    tree,
    Xc_test,
    yc_test,
    scoring="f1",
    n_repeats=20,
    random_state=0
)

for name, importance in zip(X.columns, tree_importance.importances_mean):
    print(name, ":", importance)

# combine all feature importance methods

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Raw coefficients": model.coef_,
    "Standardized coefficients": standard_model[-1].coef_,
    "Tree importance": tree.feature_importances_,
    "KNN permutation": knn_importance.importances_mean,
    "Tree permutation": tree_importance.importances_mean
})

print("\nComplete Feature Importance Table:")
print(importance_df.round(4))

# plot three importance methods
importance_df.set_index("Feature")[
    ["Standardized coefficients", "Tree importance", "Tree permutation"]
].plot(kind="bar", figsize=(12, 6))

plt.title("Feature Importance Comparison")
plt.ylabel("Importance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("Figure_5.png", dpi=300, bbox_inches="tight")
plt.show()