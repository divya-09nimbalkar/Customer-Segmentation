# ============================================================
# Customer Segmentation — K-Means Clustering + PCA
# Author  : Divya Nimbalkar
# GitHub  : https://github.com/divya-09nimbalkar
# Dataset : Synthetic customer data (generated, no download)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

np.random.seed(42)

# ── 1. Generate Synthetic Customer Data ──────────────────────
print("=" * 55)
print("   CUSTOMER SEGMENTATION — K-Means + PCA")
print("=" * 55)

n = 300
df = pd.DataFrame({
    "Age"             : np.random.randint(18, 70, n),
    "Annual_Income_k" : np.random.randint(15, 120, n),
    "Spending_Score"  : np.random.randint(1, 100, n),
    "Purchase_Freq"   : np.random.randint(1, 50, n),
    "Avg_Order_Value" : np.random.randint(20, 500, n),
})

# Inject realistic clusters
df.loc[0:59,   "Annual_Income_k"] = np.random.randint(15, 35, 60)
df.loc[0:59,   "Spending_Score"]  = np.random.randint(60, 100, 60)
df.loc[60:119, "Annual_Income_k"] = np.random.randint(70, 120, 60)
df.loc[60:119, "Spending_Score"]  = np.random.randint(60, 100, 60)
df.loc[120:179,"Annual_Income_k"] = np.random.randint(15, 40, 60)
df.loc[120:179,"Spending_Score"]  = np.random.randint(1, 40, 60)

print(f"\n Dataset shape : {df.shape}")
print(f"\n First 5 rows:\n{df.head()}")
print(f"\n Statistics:\n{df.describe().round(1)}")

# ── 2. Preprocessing ─────────────────────────────────────────
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df)

# ── 3. Elbow Method — Find Optimal K ─────────────────────────
inertias    = []
sil_scores  = []
k_range     = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(k_range, inertias, "bo-", linewidth=2)
ax1.set_xlabel("Number of Clusters (k)")
ax1.set_ylabel("Inertia (WCSS)")
ax1.set_title("Elbow Method")
ax1.axvline(x=4, color="red", linestyle="--", alpha=0.7, label="Optimal k=4")
ax1.legend()

ax2.plot(k_range, sil_scores, "go-", linewidth=2)
ax2.set_xlabel("Number of Clusters (k)")
ax2.set_ylabel("Silhouette Score")
ax2.set_title("Silhouette Score")
ax2.axvline(x=4, color="red", linestyle="--", alpha=0.7, label="Optimal k=4")
ax2.legend()

plt.tight_layout()
plt.savefig("elbow_silhouette.png", dpi=150)
plt.close()
print("\n Saved: elbow_silhouette.png")

# ── 4. Final Clustering (k=4) ────────────────────────────────
OPTIMAL_K = 4
kmeans    = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

print(f"\n Optimal clusters : {OPTIMAL_K}")
print(f" Inertia          : {kmeans.inertia_:.2f}")
print(f" Silhouette Score : {silhouette_score(X_scaled, df['Cluster']):.4f}")

# ── 5. PCA Visualization ─────────────────────────────────────
pca        = PCA(n_components=2, random_state=42)
X_pca      = pca.fit_transform(X_scaled)
df["PC1"]  = X_pca[:, 0]
df["PC2"]  = X_pca[:, 1]

print(f"\n PCA Explained Variance : {pca.explained_variance_ratio_*100}")

plt.figure(figsize=(9, 7))
colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12"]
for c in range(OPTIMAL_K):
    mask = df["Cluster"] == c
    plt.scatter(df.loc[mask, "PC1"], df.loc[mask, "PC2"],
                c=colors[c], label=f"Cluster {c}", alpha=0.7, s=60)

centers_pca = pca.transform(kmeans.cluster_centers_)
plt.scatter(centers_pca[:, 0], centers_pca[:, 1],
            c="black", marker="X", s=200, zorder=5, label="Centroids")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.title("Customer Segments — PCA Projection")
plt.legend()
plt.tight_layout()
plt.savefig("clusters_pca.png", dpi=150)
plt.close()
print(" Saved: clusters_pca.png")

# -- 6. Cluster Profiles ------------------------------------------
profile = df.groupby("Cluster")[
    ["Age", "Annual_Income_k", "Spending_Score",
     "Purchase_Freq", "Avg_Order_Value"]
].mean().round(1)

print("\n-- Cluster Profiles (Mean Values) --")
print(profile.to_string())

# Assign business labels
cluster_labels = {
    profile["Spending_Score"].idxmax()                  : "High Value Shoppers",
    profile["Annual_Income_k"].idxmax()                 : "Affluent Low Spenders",
    profile["Annual_Income_k"].idxmin()                 : "Budget Shoppers",
}
remaining = [c for c in range(OPTIMAL_K) if c not in cluster_labels]
for c in remaining:
    cluster_labels[c] = "Moderate Spenders"

print("\n-- Business Segment Labels --")
for c, label in sorted(cluster_labels.items()):
    size = (df["Cluster"] == c).sum()
    print(f" Cluster {c} ({size:3d} customers): {label}")

# -- 7. Heatmap ------------------------------------------------
plt.figure(figsize=(8, 4))
sns.heatmap(profile.T, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5)
plt.title("Cluster Feature Heatmap")
plt.tight_layout()
plt.savefig("cluster_heatmap.png", dpi=150)
plt.close()
print(" Saved: cluster_heatmap.png")

print("\n Done!")