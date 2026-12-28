"""
Customer Segmentation using K-Means
Classroom exercise using Mall_Customers_Classroom.csv.

The supplied CSV is synthetic classroom data, not real customer records.
The model uses Annual Income and Spending Score only.
CustomerID is an identifier and is not used as a model feature.
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# 1. LOAD THE CSV FILE
# Keep this Python file and the CSV file in the same folder.
df = pd.read_csv("Mall_Customers_Classroom.csv")

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())


# 2. SELECT FEATURES
feature_columns = [
    "Annual Income (k$)",
    "Spending Score (1-100)"
]
features = df[feature_columns].copy()
features = features.fillna(features.median())


# 3. SCALE THE FEATURES
scaler = StandardScaler()
X = scaler.fit_transform(features)


# 4. ELBOW METHOD
inertias = []
k_values = range(1, 11)

for k in k_values:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X)
    inertias.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertias, marker="o")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.xticks(list(k_values))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# 5. SILHOUETTE SCORE
silhouette_values = []
candidate_k = range(2, 11)

for k in candidate_k:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    score = silhouette_score(X, labels)
    silhouette_values.append(score)

print("\nSilhouette scores:")
for k, score in zip(candidate_k, silhouette_values):
    print(f"K = {k}: {score:.3f}")

plt.figure(figsize=(8, 5))
plt.plot(list(candidate_k), silhouette_values, marker="o")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Average silhouette score")
plt.title("Silhouette Score for Different K Values")
plt.xticks(list(candidate_k))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# 6. TRAIN THE FINAL K-MEANS MODEL
# Start with K=5 for this classroom dataset.
# In a real project, choose K after inspecting the plots and profiles.
chosen_k = 5

kmeans = KMeans(
    n_clusters=chosen_k,
    random_state=42,
    n_init=10
)
df["Cluster"] = kmeans.fit_predict(X)


# 7. VISUALISE THE CUSTOMER SEGMENTS
plt.figure(figsize=(9, 6))
scatter = plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="viridis",
    s=55,
    alpha=0.8
)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title(f"Customer Segmentation using K-Means (K={chosen_k})")
plt.colorbar(scatter, label="Cluster ID")
plt.tight_layout()
plt.show()


# 8. DISPLAY CLUSTER PROFILES IN ORIGINAL UNITS
profile = df.groupby("Cluster").agg(
    Customer_Count=("CustomerID", "count"),
    Average_Age=("Age", "mean"),
    Average_Annual_Income=("Annual Income (k$)", "mean"),
    Average_Spending_Score=("Spending Score (1-100)", "mean")
).round(1)

print("\nCustomer profile for each cluster:")
print(profile)


# 9. SAVE THE RESULT
output_file = "Customer_Segments_Output.csv"
df.to_csv(output_file, index=False)
print(f"\nSaved results to: {output_file}")

print("\nTeaching reminder:")
print("- Cluster IDs are arbitrary identifiers, not rankings.")
print("- Name each cluster only after checking its actual averages.")
print("- The supplied records are synthetic classroom examples.")
