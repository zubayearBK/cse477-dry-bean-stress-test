import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import warnings
warnings.filterwarnings("ignore")

import gc
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler, normalize
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LinearRegression
from mlxtend.frequent_patterns import association_rules, fpgrowth

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#2c3e50"
plt.rcParams["axes.linewidth"] = 0.8

SEEDS = list(range(42, 52))
GRACEFUL_F1_DROP_THRESHOLD = 0.02


def analyze_similarity_and_distances(df_clean, k=10, random_state=42):
    features = [c for c in df_clean.columns if c != "Class"]
    X_raw = df_clean[features].values
    y = df_clean["Class"].values

    scaler_std = StandardScaler()
    X_std = scaler_std.fit_transform(X_raw)

    scaler_minmax = MinMaxScaler()
    X_minmax = scaler_minmax.fit_transform(X_raw)

    scaler_robust = RobustScaler()
    X_robust = scaler_robust.fit_transform(X_raw)

    nn_l2 = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(X_std)
    _, idx_l2 = nn_l2.kneighbors(X_std)

    nn_l1 = NearestNeighbors(n_neighbors=k + 1, metric="manhattan").fit(X_std)
    _, idx_l1 = nn_l1.kneighbors(X_std)

    X_unit = normalize(X_std, norm="l2")
    nn_cos = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(X_unit)
    _, idx_cos = nn_cos.kneighbors(X_unit)

    nn_raw = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(X_raw)
    _, idx_raw = nn_raw.kneighbors(X_raw)

    nn_mm = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(X_minmax)
    _, idx_mm = nn_mm.kneighbors(X_minmax)

    nn_rob = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(X_robust)
    _, idx_rob = nn_rob.kneighbors(X_robust)

    idx_l2_k = idx_l2[:, 1:]
    idx_l1_k = idx_l1[:, 1:]
    idx_cos_k = idx_cos[:, 1:]
    idx_raw_k = idx_raw[:, 1:]
    idx_mm_k = idx_mm[:, 1:]
    idx_rob_k = idx_rob[:, 1:]

    def calc_jaccard(a_mat, b_mat):
        n = a_mat.shape[0]
        jaccards = np.empty(n)
        for i in range(n):
            sa = set(a_mat[i])
            sb = set(b_mat[i])
            jaccards[i] = len(sa.intersection(sb)) / len(sa.union(sb))
        return float(np.mean(jaccards))

    def calc_purity(idx_mat):
        n = idx_mat.shape[0]
        purities = np.empty(n)
        for i in range(n):
            c_target = y[i]
            nbr_classes = y[idx_mat[i]]
            purities[i] = np.mean(nbr_classes == c_target)
        return float(np.mean(purities))

    jaccard_l2_l1 = calc_jaccard(idx_l2_k, idx_l1_k)
    jaccard_l2_cos = calc_jaccard(idx_l2_k, idx_cos_k)
    jaccard_l1_cos = calc_jaccard(idx_l1_k, idx_cos_k)

    agree_1nn_l2_l1 = float(np.mean(idx_l2[:, 1] == idx_l1[:, 1]))
    agree_1nn_l2_cos = float(np.mean(idx_l2[:, 1] == idx_cos[:, 1]))

    jaccard_raw_std = calc_jaccard(idx_raw_k, idx_l2_k)
    jaccard_mm_std = calc_jaccard(idx_mm_k, idx_l2_k)
    jaccard_rob_std = calc_jaccard(idx_rob_k, idx_l2_k)

    purity_l2 = calc_purity(idx_l2_k)
    purity_l1 = calc_purity(idx_l1_k)
    purity_cos = calc_purity(idx_cos_k)
    purity_raw = calc_purity(idx_raw_k)
    purity_mm = calc_purity(idx_mm_k)
    purity_rob = calc_purity(idx_rob_k)

    comparison_records = [
        {"Comparison_Type": "Distance Metric", "Metric_A": "Euclidean (L2, Std)", "Metric_B": "Manhattan (L1, Std)", "Jaccard_Overlap_k10": jaccard_l2_l1, "Exact_1NN_Agreement": agree_1nn_l2_l1, "Neighbor_Purity_A": purity_l2, "Neighbor_Purity_B": purity_l1},
        {"Comparison_Type": "Distance Metric", "Metric_A": "Euclidean (L2, Std)", "Metric_B": "Cosine Similarity (Std)", "Jaccard_Overlap_k10": jaccard_l2_cos, "Exact_1NN_Agreement": agree_1nn_l2_cos, "Neighbor_Purity_A": purity_l2, "Neighbor_Purity_B": purity_cos},
        {"Comparison_Type": "Distance Metric", "Metric_A": "Manhattan (L1, Std)", "Metric_B": "Cosine Similarity (Std)", "Jaccard_Overlap_k10": jaccard_l1_cos, "Exact_1NN_Agreement": float(np.mean(idx_l1[:, 1] == idx_cos[:, 1])), "Neighbor_Purity_A": purity_l1, "Neighbor_Purity_B": purity_cos},
        {"Comparison_Type": "Scaling Distortion", "Metric_A": "Unscaled (Raw Euclidean)", "Metric_B": "StandardScaler (L2)", "Jaccard_Overlap_k10": jaccard_raw_std, "Exact_1NN_Agreement": float(np.mean(idx_raw[:, 1] == idx_l2[:, 1])), "Neighbor_Purity_A": purity_raw, "Neighbor_Purity_B": purity_l2},
        {"Comparison_Type": "Scaling Distortion", "Metric_A": "MinMaxScaler (L2)", "Metric_B": "StandardScaler (L2)", "Jaccard_Overlap_k10": jaccard_mm_std, "Exact_1NN_Agreement": float(np.mean(idx_mm[:, 1] == idx_l2[:, 1])), "Neighbor_Purity_A": purity_mm, "Neighbor_Purity_B": purity_l2},
        {"Comparison_Type": "Scaling Distortion", "Metric_A": "RobustScaler (L2)", "Metric_B": "StandardScaler (L2)", "Jaccard_Overlap_k10": jaccard_rob_std, "Exact_1NN_Agreement": float(np.mean(idx_rob[:, 1] == idx_l2[:, 1])), "Neighbor_Purity_A": purity_rob, "Neighbor_Purity_B": purity_l2},
    ]
    comp_df = pd.DataFrame(comparison_records)
    comp_df.to_csv("results/tables/distance_similarity_comparison.csv", index=False)

    summary_metrics = {
        "jaccard_overlap_l2_l1": jaccard_l2_l1,
        "agreement_1nn_l2_l1": agree_1nn_l2_l1,
        "jaccard_overlap_l2_cos": jaccard_l2_cos,
        "agreement_1nn_l2_cos": agree_1nn_l2_cos,
        "jaccard_raw_to_standardized": jaccard_raw_std,
        "agreement_1nn_raw_to_standardized": float(np.mean(idx_raw[:, 1] == idx_l2[:, 1])),
        "jaccard_minmax_to_standardized": jaccard_mm_std,
        "agreement_1nn_minmax_to_standardized": float(np.mean(idx_mm[:, 1] == idx_l2[:, 1])),
        "jaccard_robust_to_standardized": jaccard_rob_std,
        "purity_l2": purity_l2,
        "purity_l1": purity_l1,
        "purity_cos": purity_cos,
        "purity_raw": purity_raw,
        "purity_minmax": purity_mm,
        "purity_robust": purity_rob,
    }
    return comp_df, summary_metrics


def plot_similarity_distance_comparison(comp_df, summary_metrics, output_prefix="results/figures/fig08_similarity_distance_comparison"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    dist_rows = comp_df[comp_df["Comparison_Type"] == "Distance Metric"]
    labels_d = ["L2 vs L1", "L2 vs Cosine", "L1 vs Cosine"]
    x_d = np.arange(len(labels_d))
    w = 0.35

    axes[0].bar(x_d - w / 2, dist_rows["Jaccard_Overlap_k10"], width=w, label="Jaccard Overlap (k=10)", color="#2980b9", alpha=0.9)
    axes[0].bar(x_d + w / 2, dist_rows["Exact_1NN_Agreement"], width=w, label="Exact 1-NN Agreement", color="#27ae60", alpha=0.9)
    axes[0].set_xticks(x_d)
    axes[0].set_xticklabels(labels_d, fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Metric Score", fontsize=10, fontweight="bold")
    axes[0].set_title("Metric Concordance under Standardized Scaling", fontsize=11, fontweight="bold")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(loc="upper right", frameon=True)
    for i in x_d:
        j_val = dist_rows["Jaccard_Overlap_k10"].iloc[i]
        a_val = dist_rows["Exact_1NN_Agreement"].iloc[i]
        axes[0].text(i - w / 2, j_val + 0.02, f"{j_val:.2f}", ha="center", fontsize=9, fontweight="bold")
        axes[0].text(i + w / 2, a_val + 0.02, f"{a_val:.2f}", ha="center", fontsize=9, fontweight="bold")

    scale_rows = comp_df[comp_df["Comparison_Type"] == "Scaling Distortion"]
    labels_s = ["Raw vs Std", "MinMax vs Std", "Robust vs Std"]
    x_s = np.arange(len(labels_s))

    axes[1].bar(x_s - w / 2, scale_rows["Jaccard_Overlap_k10"], width=w, label="Jaccard Overlap (k=10)", color="#c0392b", alpha=0.9)
    axes[1].bar(x_s + w / 2, scale_rows["Exact_1NN_Agreement"], width=w, label="Exact 1-NN Agreement", color="#8e44ad", alpha=0.9)
    axes[1].set_xticks(x_s)
    axes[1].set_xticklabels(labels_s, fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Metric Score", fontsize=10, fontweight="bold")
    axes[1].set_title("Distortion from StandardScaler Euclidean Baseline", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(loc="upper right", frameon=True)
    for i in x_s:
        j_val = scale_rows["Jaccard_Overlap_k10"].iloc[i]
        a_val = scale_rows["Exact_1NN_Agreement"].iloc[i]
        axes[1].text(i - w / 2, j_val + 0.02, f"{j_val:.2f}", ha="center", fontsize=9, fontweight="bold")
        axes[1].text(i + w / 2, a_val + 0.02, f"{a_val:.2f}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.close()


def run_kmeans_sweep(X_std, y_true, k_range=range(2, 11), random_state=42):
    sample_size = min(3500, len(X_std))
    rng = np.random.RandomState(random_state)
    sample_indices = rng.choice(len(X_std), size=sample_size, replace=False)
    X_sub = X_std[sample_indices]

    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_std)
        inertia = float(km.inertia_)
        sil = float(silhouette_score(X_sub, labels[sample_indices], random_state=random_state))
        ari = float(adjusted_rand_score(y_true, labels))
        nmi = float(normalized_mutual_info_score(y_true, labels))
        results.append({
            "k": k,
            "Inertia": inertia,
            "Silhouette_Score": sil,
            "Adjusted_Rand_Index": ari,
            "Normalized_Mutual_Info": nmi
        })
    sweep_df = pd.DataFrame(results)
    sweep_df.to_csv("results/tables/kmeans_sweep_metrics.csv", index=False)
    return sweep_df


def plot_kmeans_elbow_silhouette(sweep_df, output_prefix="results/figures/fig09_kmeans_elbow_silhouette"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    axes[0].plot(sweep_df["k"], sweep_df["Inertia"], marker="o", color="#2980b9", lw=2.2, markersize=7)
    axes[0].set_xlabel("Number of Clusters (k)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=10, fontweight="bold")
    axes[0].set_title("k-Means Elbow Method", fontsize=11, fontweight="bold")
    axes[0].axvline(7, color="#c0392b", linestyle="--", alpha=0.8, label="Ground Truth (k=7)")
    axes[0].legend(loc="upper right")

    axes[1].plot(sweep_df["k"], sweep_df["Silhouette_Score"], marker="s", color="#27ae60", lw=2.2, markersize=7, label="Silhouette Score")
    axes[1].plot(sweep_df["k"], sweep_df["Adjusted_Rand_Index"], marker="^", color="#8e44ad", lw=2.2, markersize=7, label="Adjusted Rand Index")
    axes[1].set_xlabel("Number of Clusters (k)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Validation Metric", fontsize=10, fontweight="bold")
    axes[1].set_title("Silhouette and Ground-Truth Recovery vs Cluster Count", fontsize=11, fontweight="bold")
    axes[1].axvline(7, color="#c0392b", linestyle="--", alpha=0.8, label="Ground Truth (k=7)")
    axes[1].legend(loc="center right")

    plt.tight_layout()
    plt.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.close()


def run_dbscan_analysis_and_grid(df_clean, features=None, output_table_path="results/tables/dbscan_grid_search.csv",
                                 output_fig_path="results/figures/fig09b_dbscan_kdistance_and_grid.png"):
    if features is None:
        features = [c for c in df_clean.columns if c != "Class"]
    X_raw = df_clean[features].values
    y = df_clean["Class"].values
    X_std = StandardScaler().fit_transform(X_raw)
    
    eps_values = [0.8, 1.0, 1.2, 1.5, 1.8, 2.0]
    min_samples_values = [10, 16, 32]
    records = []
    
    for ms in min_samples_values:
        for eps in eps_values:
            db = DBSCAN(eps=eps, min_samples=ms)
            labels = db.fit_predict(X_std)
            n_clusters = len(set(labels) - {-1})
            noise_count = int(np.sum(labels == -1))
            noise_pct = float(noise_count / len(labels) * 100)
            ari = float(adjusted_rand_score(y, labels))
            nmi = float(normalized_mutual_info_score(y, labels))
            valid_mask = labels != -1
            sil = float(silhouette_score(X_std[valid_mask], labels[valid_mask], sample_size=3500, random_state=42)) if (n_clusters >= 2 and np.sum(valid_mask) > 100) else 0.0
            records.append({
                "eps": eps,
                "min_samples": ms,
                "Clusters_Discovered": n_clusters,
                "Noise_Records": noise_count,
                "Noise_Percentage": round(noise_pct, 2),
                "Adjusted_Rand_Index": round(ari, 4),
                "Normalized_Mutual_Info": round(nmi, 4),
                "Silhouette_Score": round(sil, 4)
            })
            
    grid_df = pd.DataFrame(records)
    if output_table_path:
        os.makedirs(os.path.dirname(output_table_path), exist_ok=True)
        grid_df.to_csv(output_table_path, index=False)
        
    k_values = [10, 16, 32]
    k_distances = {}
    for k in k_values:
        nn = NearestNeighbors(n_neighbors=k).fit(X_std)
        distances, _ = nn.kneighbors(X_std)
        k_distances[k] = np.sort(distances[:, -1])[::-1]
        
    if output_fig_path:
        os.makedirs(os.path.dirname(output_fig_path), exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)
        
        for k in k_values:
            axes[0].plot(k_distances[k], label=f"k = {k}", lw=1.8)
        axes[0].set_title("DBSCAN k-Distance Graph (Sorted Descending)", fontsize=11, fontweight="bold")
        axes[0].set_xlabel("Points Sorted by Distance", fontsize=10, fontweight="bold")
        axes[0].set_ylabel("Distance to k-th Nearest Neighbor", fontsize=10, fontweight="bold")
        axes[0].axhline(1.5, color="#c0392b", linestyle="--", label="Selected eps = 1.5")
        axes[0].axhline(1.2, color="#e67e22", linestyle=":", label="Knee Region eps = 1.2")
        axes[0].legend(loc="upper right", frameon=True)
        axes[0].set_ylim(0, 5.0)
        
        pivot_ari = grid_df.pivot(index="min_samples", columns="eps", values="Adjusted_Rand_Index")
        sns.heatmap(pivot_ari, annot=True, fmt=".4f", cmap="YlGnBu", ax=axes[1], cbar_kws={"label": "Adjusted Rand Index"})
        axes[1].set_title("DBSCAN Grid Search: Parameter Sensitivity on ARI", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Epsilon (eps)", fontsize=10, fontweight="bold")
        axes[1].set_ylabel("Minimum Samples (min_samples)", fontsize=10, fontweight="bold")
        
        plt.tight_layout()
        plt.savefig(output_fig_path, dpi=300, bbox_inches="tight")
        pdf_path = output_fig_path.replace(".png", ".pdf")
        plt.savefig(pdf_path, bbox_inches="tight")
        plt.close()
        
    return grid_df


def run_clustering_comparison(X_std, y_true, df_clean, random_state=42):
    features = [c for c in df_clean.columns if c != "Class"]

    km7 = KMeans(n_clusters=7, random_state=random_state, n_init=10)
    km_labels = km7.fit_predict(X_std)

    hier = AgglomerativeClustering(n_clusters=7, linkage="ward")
    hier_labels = hier.fit_predict(X_std)

    db = DBSCAN(eps=1.5, min_samples=10)
    db_labels = db.fit_predict(X_std)

    sil_km = float(silhouette_score(X_std, km_labels))
    gc.collect()
    ari_km = float(adjusted_rand_score(y_true, km_labels))
    nmi_km = float(normalized_mutual_info_score(y_true, km_labels))
    ch_km = float(calinski_harabasz_score(X_std, km_labels))
    db_km = float(davies_bouldin_score(X_std, km_labels))

    sil_hier = float(silhouette_score(X_std, hier_labels))
    gc.collect()
    ari_hier = float(adjusted_rand_score(y_true, hier_labels))
    nmi_hier = float(normalized_mutual_info_score(y_true, hier_labels))
    ch_hier = float(calinski_harabasz_score(X_std, hier_labels))
    db_hier = float(davies_bouldin_score(X_std, hier_labels))

    valid_db_mask = db_labels != -1
    db_n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    sil_db = float(silhouette_score(X_std[valid_db_mask], db_labels[valid_db_mask])) if (db_n_clusters >= 2 and np.sum(valid_db_mask) > 100) else 0.0
    gc.collect()
    ari_db = float(adjusted_rand_score(y_true, db_labels))
    nmi_db = float(normalized_mutual_info_score(y_true, db_labels))
    db_noise_count = int(np.sum(db_labels == -1))
    db_noise_pct = float(db_noise_count / len(X_std) * 100)

    comparison_records = [
        {"Algorithm": "k-Means (k=7)", "Evaluated_Instances": len(X_std), "Clusters_Discovered": 7, "Noise_Records": 0, "Noise_Percentage": 0.0, "Silhouette_Score": sil_km, "Calinski_Harabasz": ch_km, "Davies_Bouldin": db_km, "Adjusted_Rand_Index": ari_km, "Normalized_Mutual_Info": nmi_km},
        {"Algorithm": "Hierarchical Ward (k=7)", "Evaluated_Instances": len(X_std), "Clusters_Discovered": 7, "Noise_Records": 0, "Noise_Percentage": 0.0, "Silhouette_Score": sil_hier, "Calinski_Harabasz": ch_hier, "Davies_Bouldin": db_hier, "Adjusted_Rand_Index": ari_hier, "Normalized_Mutual_Info": nmi_hier},
        {"Algorithm": "DBSCAN (eps=1.5, min_samples=10)", "Evaluated_Instances": len(X_std), "Clusters_Discovered": db_n_clusters, "Noise_Records": db_noise_count, "Noise_Percentage": db_noise_pct, "Silhouette_Score": sil_db, "Calinski_Harabasz": float(calinski_harabasz_score(X_std[valid_db_mask], db_labels[valid_db_mask])), "Davies_Bouldin": float(davies_bouldin_score(X_std[valid_db_mask], db_labels[valid_db_mask])), "Adjusted_Rand_Index": ari_db, "Normalized_Mutual_Info": nmi_db},
    ]
    comp_df = pd.DataFrame(comparison_records)
    comp_df.to_csv("results/tables/clustering_comparison.csv", index=False)

    df_profiles = df_clean.copy()
    df_profiles["kmeans_cluster"] = km_labels
    cluster_profiles = df_profiles.groupby("kmeans_cluster")[features].mean()
    cluster_profiles["record_count"] = df_profiles.groupby("kmeans_cluster").size()
    cluster_profiles.to_csv("results/tables/kmeans_cluster_profiles.csv")

    contingency = pd.crosstab(y_true, km_labels, rownames=["Cultivar"], colnames=["Cluster"])

    clustering_metrics = {
        "kmeans_k7_ari": ari_km,
        "kmeans_k7_nmi": nmi_km,
        "kmeans_k7_silhouette": sil_km,
        "hierarchical_k7_ari": ari_hier,
        "hierarchical_k7_nmi": nmi_hier,
        "hierarchical_k7_silhouette": sil_hier,
        "dbscan_clusters": db_n_clusters,
        "dbscan_noise_count": db_noise_count,
        "dbscan_noise_pct": db_noise_pct,
        "dbscan_ari": ari_db,
    }
    hier_idx = np.arange(len(X_std))
    return comp_df, km_labels, hier_labels, hier_idx, db_labels, contingency, clustering_metrics


def plot_clustering_comparison_pca(X_pca_2d, y_true, km_labels, hier_labels, hier_idx, db_labels, contingency, output_prefix="results/figures/fig10_clustering_comparison_pca"):
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=300)

    classes = np.unique(y_true)
    class_palette = sns.color_palette("tab10", n_colors=len(classes))
    class_color_map = {cls: class_palette[i] for i, cls in enumerate(classes)}

    for cls in classes:
        mask = y_true == cls
        axes[0, 0].scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1], c=[class_color_map[cls]], label=cls, s=10, alpha=0.6, edgecolors="none")
    axes[0, 0].set_title("Ground Truth Cultivars (2D PCA)", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel("Principal Component 1 (Size)", fontsize=10, fontweight="bold")
    axes[0, 0].set_ylabel("Principal Component 2 (Shape)", fontsize=10, fontweight="bold")
    axes[0, 0].legend(frameon=True, markerscale=2.5, fontsize=8.5, loc="upper right")

    km_palette = sns.color_palette("Set2", n_colors=7)
    for k in range(7):
        mask = km_labels == k
        axes[0, 1].scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1], color=km_palette[k], label=f"Cluster {k}", s=10, alpha=0.6, edgecolors="none")
    axes[0, 1].set_title("k-Means Clustering Solution (k=7)", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Principal Component 1 (Size)", fontsize=10, fontweight="bold")
    axes[0, 1].set_ylabel("Principal Component 2 (Shape)", fontsize=10, fontweight="bold")
    axes[0, 1].legend(frameon=True, markerscale=2.5, fontsize=8.5, loc="upper right")

    db_unique = np.unique(db_labels)
    db_colors = {-1: "#7f8c8d", 0: "#2980b9", 1: "#e74c3c"}
    for db_c in db_unique:
        mask = db_labels == db_c
        lbl = "Noise / Outlier (-1)" if db_c == -1 else f"Dense Cluster {db_c}"
        clr = db_colors.get(db_c, "#27ae60")
        axes[1, 0].scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1], color=clr, label=lbl, s=12, alpha=0.7 if db_c != -1 else 0.4, edgecolors="none")
    axes[1, 0].set_title("DBSCAN Density Partition (eps=1.5, min_samples=10)", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Principal Component 1 (Size)", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("Principal Component 2 (Shape)", fontsize=10, fontweight="bold")
    axes[1, 0].legend(frameon=True, markerscale=2.5, fontsize=8.5, loc="upper right")

    sns.heatmap(contingency, annot=True, fmt="d", cmap="Blues", cbar=True, ax=axes[1, 1])
    axes[1, 1].set_title("k-Means Cluster vs True Cultivar Contingency", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("k-Means Cluster Index", fontsize=10, fontweight="bold")
    axes[1, 1].set_ylabel("True Bean Cultivar", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.close()


def train_and_evaluate_classifiers(X_train, X_test, y_train, y_test, random_state=42):
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_test_std = scaler.transform(X_test)

    best_dt = None
    best_cv_f1 = -1.0
    best_params = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    for max_depth in [6, 8, 10, 12]:
        for min_samples_leaf in [2, 5, 10]:
            clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=random_state)
            scores = cross_val_score(clf, X_train_std, y_train, cv=cv, scoring="f1_macro")
            mean_score = float(np.mean(scores))
            if mean_score > best_cv_f1:
                best_cv_f1 = mean_score
                best_dt = clf
                best_params = {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf}

    best_dt.fit(X_train_std, y_train)

    rule_clf = DecisionTreeClassifier(max_depth=4, random_state=random_state)
    rule_clf.fit(X_train_std, y_train)

    gnb = GaussianNB()
    gnb.fit(X_train_std, y_train)

    knn = KNeighborsClassifier(n_neighbors=7, metric="euclidean")
    knn.fit(X_train_std, y_train)

    models = {
        "Decision Tree (Tuned)": best_dt,
        "Depth-4 Tree Rule Extraction": rule_clf,
        "Gaussian Naive Bayes": gnb,
        "k-Nearest Neighbors (k=7)": knn,
    }

    eval_records = []
    per_class_dfs = []
    class_names = sorted(list(y_train.unique()))

    for name, model in models.items():
        y_pred = model.predict(X_test_std)
        acc = float(accuracy_score(y_test, y_pred))
        macro_p = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        macro_r = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        cv_f1 = float(np.mean(cross_val_score(model, X_train_std, y_train, cv=cv, scoring="f1_macro")))

        eval_records.append({
            "Classifier": name,
            "Accuracy": acc,
            "Macro_Precision": macro_p,
            "Macro_Recall": macro_r,
            "Macro_F1": macro_f1,
            "Weighted_F1": weighted_f1,
            "CV_5Fold_Macro_F1": cv_f1,
        })

        rep_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        for cls in class_names:
            if cls in rep_dict:
                per_class_dfs.append({
                    "Classifier": name,
                    "Cultivar": cls,
                    "Precision": float(rep_dict[cls]["precision"]),
                    "Recall": float(rep_dict[cls]["recall"]),
                    "F1_Score": float(rep_dict[cls]["f1-score"]),
                    "Support": int(rep_dict[cls]["support"]),
                })

    comparison_df = pd.DataFrame(eval_records)
    comparison_df.to_csv("results/tables/classification_comparison.csv", index=False)

    per_class_df = pd.DataFrame(per_class_dfs)
    per_class_df.to_csv("results/tables/per_class_classification_report.csv", index=False)

    rule_text = export_text(rule_clf, feature_names=list(X_train.columns))

    summary_metrics = {
        "dt_best_params": best_params,
        "dt_cv_f1": best_cv_f1,
        "dt_test_accuracy": float(comparison_df[comparison_df["Classifier"] == "Decision Tree (Tuned)"]["Accuracy"].values[0]),
        "dt_test_macro_f1": float(comparison_df[comparison_df["Classifier"] == "Decision Tree (Tuned)"]["Macro_F1"].values[0]),
        "rule_clf_macro_f1": float(comparison_df[comparison_df["Classifier"] == "Depth-4 Tree Rule Extraction"]["Macro_F1"].values[0]),
        "gnb_test_macro_f1": float(comparison_df[comparison_df["Classifier"] == "Gaussian Naive Bayes"]["Macro_F1"].values[0]),
        "knn_test_macro_f1": float(comparison_df[comparison_df["Classifier"] == "k-Nearest Neighbors (k=7)"]["Macro_F1"].values[0]),
    }
    return comparison_df, per_class_df, models, rule_text, scaler, X_test_std, summary_metrics


def plot_classification_results(models, X_test_std, y_test, class_names, per_class_df, output_prefix="results/figures/fig11_classification_confusion_matrices"):
    fig, axes = plt.subplots(2, 2, figsize=(15, 13), dpi=300)
    axes = axes.flatten()

    for idx, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test_std)
        cm = confusion_matrix(y_test, y_pred, labels=class_names)
        ax = axes[idx]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax, cbar=False)
        ax.set_title(f"{name} Confusion Matrix", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Cultivar", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("True Cultivar", fontsize=9.5, fontweight="bold")
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.close()


def mine_morphological_association_rules(df_clean, min_support=0.02, min_confidence=0.30):
    features = [c for c in df_clean.columns if c != "Class"]
    disc_df = pd.DataFrame()
    for col in features:
        disc_df[col] = pd.qcut(df_clean[col], q=3, labels=[f"{col}_Low", f"{col}_Med", f"{col}_High"], duplicates="drop").astype(str)
    disc_df["Class"] = df_clean["Class"].values

    basket_df = pd.get_dummies(disc_df, prefix="", prefix_sep="")
    frequent_itemsets = fpgrowth(basket_df, min_support=min_support, use_colnames=True, max_len=4)
    all_rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)

    classes = set(df_clean["Class"].unique())
    car_mask = all_rules["consequents"].apply(lambda c: len(c) == 1 and list(c)[0] in classes)
    car_rules = all_rules[car_mask].copy()
    print(f"Stage 11 complete: {len(car_rules)} rules", flush=True)

    car_rules["consequent_class"] = car_rules["consequents"].apply(lambda c: list(c)[0])
    car_rules["antecedent_desc"] = car_rules["antecedents"].apply(lambda a: " AND ".join(list(a)))
    car_rules = car_rules.sort_values(by="lift", ascending=False).reset_index(drop=True)

    export_df = car_rules[["antecedent_desc", "consequent_class", "support", "confidence", "lift"]].copy()
    export_df.columns = ["Antecedent_Conditions", "Target_Cultivar", "Support", "Confidence", "Lift"]
    export_df.to_csv("results/tables/morphological_association_rules.csv", index=False)

    return car_rules, len(car_rules)


def plot_association_rules(car_rules, output_prefix="results/figures/fig12_association_rules_scatter"):
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
    scatter = ax.scatter(
        car_rules["support"], car_rules["confidence"],
        c=car_rules["lift"], cmap="viridis", s=45, alpha=0.85, edgecolors="k", linewidths=0.4
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Rule Lift", fontsize=10, fontweight="bold")

    top_distinct = car_rules.groupby("consequent_class").head(1).sort_values(by="confidence", ascending=False).reset_index(drop=True)
    upper_slots = [
        dict(xytext=(0.105, 1.030), rad=0.04, shrinkB=8),
        dict(xytext=(0.165, 0.980), rad=-0.03, shrinkB=8),
        dict(xytext=(0.105, 0.925), rad=0.02, shrinkB=8),
        dict(xytext=(0.165, 0.870), rad=-0.03, shrinkB=8),
        dict(xytext=(0.105, 0.815), rad=-0.03, shrinkB=8),
        dict(xytext=(0.165, 0.755), rad=-0.03, shrinkB=8),
    ]
    lower_slots = [
        dict(xytext=(0.155, 0.345), rad=0.0, shrinkB=8),
    ]
    upper_idx = 0
    lower_idx = 0
    annotations = []
    for _, row in top_distinct.iterrows():
        c_name = row["consequent_class"]
        if row["confidence"] >= 0.60 and upper_idx < len(upper_slots):
            spec = upper_slots[upper_idx]
            upper_idx += 1
        elif lower_idx < len(lower_slots):
            spec = lower_slots[lower_idx]
            lower_idx += 1
        else:
            spec = dict(xytext=(min(0.18, row["support"] + 0.08), row["confidence"]), rad=0.0, shrinkB=6)
        label = f"{c_name} (Lift={row['lift']:.1f}, Conf={row['confidence']:.2f})"
        txt = ax.annotate(
            label,
            xy=(row["support"], row["confidence"]),
            xytext=spec["xytext"],
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.4", alpha=0.92),
            arrowprops=dict(
                arrowstyle="->",
                color="0.3",
                lw=0.9,
                connectionstyle=f"arc3,rad={spec['rad']}",
                shrinkB=spec["shrinkB"],
                mutation_scale=8
            )
        )
        annotations.append((c_name, txt))

    ax.set_xlabel("Rule Support", fontsize=10, fontweight="bold")
    ax.set_ylabel("Rule Confidence", fontsize=10, fontweight="bold")
    ax.set_title("Morphological Class Association Rules (Support vs Confidence vs Lift)", fontsize=11, fontweight="bold")
    ax.set_xlim(0.005, 0.258)
    ax.set_ylim(0.26, 1.07)

    plt.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_box = ax.get_window_extent(renderer=renderer)
    patch_boxes = [txt.get_bbox_patch().get_window_extent(renderer=renderer) for _, txt in annotations]
    for i in range(len(patch_boxes)):
        for j in range(i + 1, len(patch_boxes)):
            assert not patch_boxes[i].overlaps(patch_boxes[j]), f"Overlap detected between {annotations[i][0]} and {annotations[j][0]}"
    for idx, (name, _) in enumerate(annotations):
        b = patch_boxes[idx]
        assert ax_box.contains(b.x0, b.y0) and ax_box.contains(b.x1, b.y1), f"Annotation {name} box is outside plot axes!"

    plt.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.close()


def fast_knn_impute_vectorized(X_tr, X_query, k=5, is_train=False, batch_size=2048):
    X_imputed = X_query.copy()
    has_nan_mask = np.isnan(X_query)
    nan_row_indices = np.where(has_nan_mask.any(axis=1))[0]
    if len(nan_row_indices) == 0:
        return X_imputed

    M_tr = (~np.isnan(X_tr)).astype(np.float32)
    Z_tr = np.nan_to_num(X_tr, nan=0.0).astype(np.float32)
    Z_tr_sq = Z_tr ** 2
    n_features = X_tr.shape[1]
    col_medians = np.nanmedian(X_tr, axis=0)

    for start in range(0, len(nan_row_indices), batch_size):
        b_rows = nan_row_indices[start:start + batch_size]
        X_b = X_query[b_rows]
        M_b = (~np.isnan(X_b)).astype(np.float32)
        Z_b = np.nan_to_num(X_b, nan=0.0).astype(np.float32)

        overlap = M_b @ M_tr.T
        dist_sq = (Z_b ** 2) @ M_tr.T + M_b @ Z_tr_sq.T - 2.0 * (Z_b @ Z_tr.T)
        dist_sq *= (float(n_features) / np.maximum(overlap, 1.0))

        if is_train:
            for i_local, r_global in enumerate(b_rows):
                dist_sq[i_local, r_global] = np.inf

        n_donors_to_fetch = min(25, dist_sq.shape[1] - 1)
        top_donors = np.argpartition(dist_sq, n_donors_to_fetch, axis=1)[:, :n_donors_to_fetch]
        row_indices = np.arange(len(b_rows))[:, None]
        sorted_order = np.argsort(dist_sq[row_indices, top_donors], axis=1)
        top_sorted = top_donors[row_indices, sorted_order]

        for i_local, r_global in enumerate(b_rows):
            miss_cols = np.where(has_nan_mask[r_global])[0]
            donors = top_sorted[i_local]
            for c in miss_cols:
                valid = donors[M_tr[donors, c] == 1.0]
                if len(valid) >= k:
                    X_imputed[r_global, c] = np.mean(X_tr[valid[:k], c])
                elif len(valid) > 0:
                    X_imputed[r_global, c] = np.mean(X_tr[valid, c])
                else:
                    X_imputed[r_global, c] = col_medians[c]

    return X_imputed


def run_stress_test_missing_data(df_clean, fractions=[0.0, 0.05, 0.10, 0.20, 0.30], seeds=SEEDS, output_prefix="results/tables/stress_test_missing_data"):
    features = [c for c in df_clean.columns if c != "Class"]
    all_seed_records = []
    paired_diff_records = []

    print("\nStarting SRQ1 Missing Data Stress Test across 10 seeds...", flush=True)
    t_start = time.time()

    for s_idx, seed in enumerate(seeds):
        t_seed = time.time()
        train_df, test_df = train_test_split(df_clean, test_size=0.20, stratify=df_clean["Class"], random_state=seed)
        X_tr_orig = train_df[features].values.astype(np.float32)
        y_tr = train_df["Class"].values
        X_te_orig = test_df[features].values.astype(np.float32)
        y_te = test_df["Class"].values
        X_fl_orig = df_clean[features].values.astype(np.float32)
        y_fl = df_clean["Class"].values

        for frac in fractions:
            rng = np.random.RandomState(seed + int(frac * 1000))

            if frac == 0.0:
                corrupted_tr = X_tr_orig.copy()
                corrupted_te = X_te_orig.copy()
                corrupted_fl = X_fl_orig.copy()
            else:
                mask_tr = rng.rand(*X_tr_orig.shape) < frac
                all_nan_tr = np.all(mask_tr, axis=1)
                if np.any(all_nan_tr):
                    mask_tr[all_nan_tr, 0] = False
                corrupted_tr = X_tr_orig.copy()
                corrupted_tr[mask_tr] = np.nan

                mask_te = rng.rand(*X_te_orig.shape) < frac
                all_nan_te = np.all(mask_te, axis=1)
                if np.any(all_nan_te):
                    mask_te[all_nan_te, 0] = False
                corrupted_te = X_te_orig.copy()
                corrupted_te[mask_te] = np.nan

                mask_fl = rng.rand(*X_fl_orig.shape) < frac
                all_nan_fl = np.all(mask_fl, axis=1)
                if np.any(all_nan_fl):
                    mask_fl[all_nan_fl, 0] = False
                corrupted_fl = X_fl_orig.copy()
                corrupted_fl[mask_fl] = np.nan

            imputer_results = {}
            for imp_type in ["Median", "KNN"]:
                if frac == 0.0:
                    scaler = StandardScaler()
                    X_tr_s = scaler.fit_transform(corrupted_tr)
                    X_te_s = scaler.transform(corrupted_te)
                    X_fl_s = scaler.fit_transform(corrupted_fl)
                elif imp_type == "Median":
                    imp = SimpleImputer(strategy="median")
                    X_tr_imp = imp.fit_transform(corrupted_tr)
                    X_te_imp = imp.transform(corrupted_te)
                    X_fl_imp = imp.fit_transform(corrupted_fl)
                    scaler = StandardScaler()
                    X_tr_s = scaler.fit_transform(X_tr_imp)
                    X_te_s = scaler.transform(X_te_imp)
                    X_fl_s = scaler.fit_transform(X_fl_imp)
                else:
                    scaler = StandardScaler()
                    X_tr_scaled_nan = scaler.fit_transform(corrupted_tr).astype(np.float32)
                    X_te_scaled_nan = scaler.transform(corrupted_te).astype(np.float32)
                    X_fl_scaled_nan = scaler.fit_transform(corrupted_fl).astype(np.float32)

                    X_tr_s = fast_knn_impute_vectorized(X_tr_scaled_nan, X_tr_scaled_nan, k=5, is_train=True)
                    X_te_s = fast_knn_impute_vectorized(X_tr_scaled_nan, X_te_scaled_nan, k=5, is_train=False)
                    X_fl_s = fast_knn_impute_vectorized(X_fl_scaled_nan, X_fl_scaled_nan, k=5, is_train=True)

                dt = DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=seed)
                dt.fit(X_tr_s, y_tr)
                dt_f1 = float(f1_score(y_te, dt.predict(X_te_s), average="macro", zero_division=0))

                rule = DecisionTreeClassifier(max_depth=4, random_state=seed)
                rule.fit(X_tr_s, y_tr)
                rule_f1 = float(f1_score(y_te, rule.predict(X_te_s), average="macro", zero_division=0))

                gnb = GaussianNB()
                gnb.fit(X_tr_s, y_tr)
                gnb_f1 = float(f1_score(y_te, gnb.predict(X_te_s), average="macro", zero_division=0))

                knn_clf = KNeighborsClassifier(n_neighbors=7)
                knn_clf.fit(X_tr_s, y_tr)
                knn_f1 = float(f1_score(y_te, knn_clf.predict(X_te_s), average="macro", zero_division=0))

                km = KMeans(n_clusters=7, random_state=seed, n_init=10)
                km_labels = km.fit_predict(X_fl_s)
                km_ari = float(adjusted_rand_score(y_fl, km_labels))
                km_sil = float(silhouette_score(X_fl_s, km_labels, sample_size=3000, random_state=seed))

                rec = {
                    "Seed": seed,
                    "Missing_Fraction": frac,
                    "Data_Quality_Pct": int((1.0 - frac) * 100),
                    "Imputer": imp_type,
                    "DT_Macro_F1": dt_f1,
                    "Rule_Macro_F1": rule_f1,
                    "GNB_Macro_F1": gnb_f1,
                    "KNN_Macro_F1": knn_f1,
                    "KMeans_ARI": km_ari,
                    "KMeans_Silhouette": km_sil
                }
                all_seed_records.append(rec)
                imputer_results[imp_type] = rec

            if frac > 0.0:
                paired_diff_records.append({
                    "Seed": seed,
                    "Missing_Fraction": frac,
                    "Data_Quality_Pct": int((1.0 - frac) * 100),
                    "DT_Diff_Median_minus_KNN": imputer_results["Median"]["DT_Macro_F1"] - imputer_results["KNN"]["DT_Macro_F1"],
                    "Rule_Diff_Median_minus_KNN": imputer_results["Median"]["Rule_Macro_F1"] - imputer_results["KNN"]["Rule_Macro_F1"],
                    "GNB_Diff_Median_minus_KNN": imputer_results["Median"]["GNB_Macro_F1"] - imputer_results["KNN"]["GNB_Macro_F1"],
                    "KNN_Diff_Median_minus_KNN": imputer_results["Median"]["KNN_Macro_F1"] - imputer_results["KNN"]["KNN_Macro_F1"],
                    "KMeans_ARI_Diff_Median_minus_KNN": imputer_results["Median"]["KMeans_ARI"] - imputer_results["KNN"]["KMeans_ARI"],
                })

        print(f"  [Seed {seed} ({s_idx+1}/10)] completed in {time.time()-t_seed:.1f}s", flush=True)

    df_seeds = pd.DataFrame(all_seed_records)
    df_seeds.to_csv("results/tables/stress_test_missing_data_seeds.csv", index=False)

    df_paired = pd.DataFrame(paired_diff_records)
    df_paired.to_csv("results/tables/stress_test_missing_paired_diff.csv", index=False)

    num_cols = ["DT_Macro_F1", "Rule_Macro_F1", "GNB_Macro_F1", "KNN_Macro_F1", "KMeans_ARI", "KMeans_Silhouette"]
    agg_mean = df_seeds.groupby(["Missing_Fraction", "Data_Quality_Pct", "Imputer"])[num_cols].mean().reset_index()
    agg_std = df_seeds.groupby(["Missing_Fraction", "Data_Quality_Pct", "Imputer"])[num_cols].std().reset_index()
    for col in num_cols:
        agg_mean[f"{col}_Std"] = agg_std[col]
    agg_mean.to_csv(f"{output_prefix}.csv", index=False)

    print(f"SRQ1 finished in {time.time()-t_start:.1f}s. Saved {output_prefix}.csv and seeds CSVs.", flush=True)
    return agg_mean


def plot_stress_test_missing_data(df_res, output_prefix="results/figures/fig13_robustness_curve_missing_data"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    clean_row = df_res[(df_res["Missing_Fraction"] == 0.0) & (df_res["Imputer"] == "Median")].iloc[0]
    clean_dt_f1 = clean_row["DT_Macro_F1"]
    threshold_dt_f1 = clean_dt_f1 - GRACEFUL_F1_DROP_THRESHOLD

    for imp, style in [("Median", "-"), ("KNN", "--")]:
        sub = df_res[df_res["Imputer"] == imp].sort_values("Data_Quality_Pct", ascending=False)
        axes[0].plot(sub["Data_Quality_Pct"], sub["DT_Macro_F1"], marker="o", linestyle=style, label=f"Decision Tree ({imp})", color="#2980b9", lw=1.8)
        if "DT_Macro_F1_Std" in sub.columns:
            axes[0].fill_between(sub["Data_Quality_Pct"], sub["DT_Macro_F1"] - sub["DT_Macro_F1_Std"], sub["DT_Macro_F1"] + sub["DT_Macro_F1_Std"], color="#2980b9", alpha=0.1)

        axes[0].plot(sub["Data_Quality_Pct"], sub["GNB_Macro_F1"], marker="^", linestyle=style, label=f"Naive Bayes ({imp})", color="#27ae60", lw=1.5)
        axes[0].plot(sub["Data_Quality_Pct"], sub["KNN_Macro_F1"], marker="s", linestyle=style, label=f"k-NN ({imp})", color="#8e44ad", lw=1.5)
        axes[0].plot(sub["Data_Quality_Pct"], sub["Rule_Macro_F1"], marker="d", linestyle=style, label=f"Depth-4 Rule ({imp})", color="#e67e22", lw=1.5)

    axes[0].axhline(threshold_dt_f1, color="#c0392b", linestyle=":", lw=1.6, label=f"DT Graceful Limit (-0.02 = {threshold_dt_f1:.3f})")
    axes[0].set_xlabel("Data Completeness (%)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Classification Macro-F1", fontsize=10, fontweight="bold")
    axes[0].set_title("Classifier Robustness vs Missingness (10-Seed Mean +/- 1SD)", fontsize=11, fontweight="bold")
    axes[0].legend(loc="lower left", fontsize=8.2, frameon=True, ncol=2)
    axes[0].set_xlim(102, 68)

    for imp, style, clr in [("Median", "-", "#c0392b"), ("KNN", "--", "#16a085")]:
        sub = df_res[df_res["Imputer"] == imp].sort_values("Data_Quality_Pct", ascending=False)
        axes[1].plot(sub["Data_Quality_Pct"], sub["KMeans_ARI"], marker="o", linestyle=style, color=clr, label=f"k-Means ARI ({imp})", lw=2)
        if "KMeans_ARI_Std" in sub.columns:
            axes[1].fill_between(sub["Data_Quality_Pct"], sub["KMeans_ARI"] - sub["KMeans_ARI_Std"], sub["KMeans_ARI"] + sub["KMeans_ARI_Std"], color=clr, alpha=0.12)
        axes[1].plot(sub["Data_Quality_Pct"], sub["KMeans_Silhouette"], marker="s", linestyle=style, color=clr, alpha=0.6, label=f"k-Means Silhouette ({imp})", lw=1.5)

    axes[1].set_xlabel("Data Completeness (%)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Clustering Validation Metric", fontsize=10, fontweight="bold")
    axes[1].set_title("k-Means Degradation vs Missingness (10-Seed Mean +/- 1SD)", fontsize=11, fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=9, frameon=True)
    axes[1].set_xlim(102, 68)

    plt.tight_layout()
    plt.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.close()


def run_stress_test_outliers(df_clean, rates=[0.0, 0.05, 0.10, 0.20], seeds=SEEDS, output_prefix="results/tables/stress_test_outliers"):
    features = [c for c in df_clean.columns if c != "Class"]
    all_seed_records = []

    print("\nStarting SRQ2 Outlier Stress Test (Dual Protocols: Train-Only vs Train+Test)...", flush=True)
    t_start = time.time()

    for s_idx, seed in enumerate(seeds):
        train_df, test_df = train_test_split(df_clean, test_size=0.20, stratify=df_clean["Class"], random_state=seed)
        X_tr_orig = train_df[features].values.astype(float)
        y_tr = train_df["Class"].values
        X_te_orig = test_df[features].values.astype(float)
        y_te = test_df["Class"].values
        X_fl_orig = df_clean[features].values.astype(float)
        y_fl = df_clean["Class"].values

        for rate in rates:
            rng = np.random.RandomState(seed + int(rate * 1000))
            X_tr_corrupt = X_tr_orig.copy()
            X_fl_corrupt = X_fl_orig.copy()
            X_te_corrupt = X_te_orig.copy()

            if rate > 0.0:
                n_tr = int(len(X_tr_corrupt) * rate)
                idx_tr = rng.choice(len(X_tr_corrupt), size=n_tr, replace=False)
                cols_tr = rng.choice(X_tr_corrupt.shape[1], size=(n_tr, 3))
                tr_stds = np.std(X_tr_corrupt, axis=0)
                for i, r_idx in enumerate(idx_tr):
                    for c_idx in cols_tr[i]:
                        X_tr_corrupt[r_idx, c_idx] += 8.0 * tr_stds[c_idx]

                n_fl = int(len(X_fl_corrupt) * rate)
                idx_fl = rng.choice(len(X_fl_corrupt), size=n_fl, replace=False)
                cols_fl = rng.choice(X_fl_corrupt.shape[1], size=(n_fl, 3))
                fl_stds = np.std(X_fl_corrupt, axis=0)
                for i, r_idx in enumerate(idx_fl):
                    for c_idx in cols_fl[i]:
                        X_fl_corrupt[r_idx, c_idx] += 8.0 * fl_stds[c_idx]

                n_te = int(len(X_te_corrupt) * rate)
                idx_te = rng.choice(len(X_te_corrupt), size=n_te, replace=False)
                cols_te = rng.choice(X_te_corrupt.shape[1], size=(n_te, 3))
                for i, r_idx in enumerate(idx_te):
                    for c_idx in cols_te[i]:
                        X_te_corrupt[r_idx, c_idx] += 8.0 * tr_stds[c_idx]

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr_corrupt)
            X_te_clean_s = scaler.transform(X_te_orig)
            X_te_corrupt_s = scaler.transform(X_te_corrupt)
            X_fl_s = scaler.fit_transform(X_fl_corrupt)

            km = KMeans(n_clusters=7, random_state=seed, n_init=10)
            km_labels = km.fit_predict(X_fl_s)
            km_ari = float(adjusted_rand_score(y_fl, km_labels))
            km_sil = float(silhouette_score(X_fl_s, km_labels, sample_size=3000, random_state=seed))

            db = DBSCAN(eps=1.5, min_samples=10)
            db_labels = db.fit_predict(X_fl_s)
            db_noise_pct = float(np.sum(db_labels == -1) / len(db_labels) * 100)
            db_ari = float(adjusted_rand_score(y_fl, db_labels))

            dt = DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=seed)
            dt.fit(X_tr_s, y_tr)

            rule = DecisionTreeClassifier(max_depth=4, random_state=seed)
            rule.fit(X_tr_s, y_tr)

            gnb = GaussianNB()
            gnb.fit(X_tr_s, y_tr)

            knn = KNeighborsClassifier(n_neighbors=7)
            knn.fit(X_tr_s, y_tr)

            for condition, x_test_eval in [("Train-Only", X_te_clean_s), ("Train+Test", X_te_corrupt_s)]:
                all_seed_records.append({
                    "Seed": seed,
                    "Condition": condition,
                    "Outlier_Rate": rate,
                    "Outlier_Pct": int(rate * 100),
                    "DT_Macro_F1": float(f1_score(y_te, dt.predict(x_test_eval), average="macro", zero_division=0)),
                    "Rule_Macro_F1": float(f1_score(y_te, rule.predict(x_test_eval), average="macro", zero_division=0)),
                    "GNB_Macro_F1": float(f1_score(y_te, gnb.predict(x_test_eval), average="macro", zero_division=0)),
                    "KNN_Macro_F1": float(f1_score(y_te, knn.predict(x_test_eval), average="macro", zero_division=0)),
                    "KMeans_ARI": km_ari,
                    "KMeans_Silhouette": km_sil,
                    "DBSCAN_Noise_Pct": db_noise_pct,
                    "DBSCAN_ARI": db_ari
                })

        print(f"  [Seed {seed} ({s_idx+1}/10)] completed.", flush=True)

    df_seeds = pd.DataFrame(all_seed_records)
    df_seeds.to_csv("results/tables/stress_test_outliers_seeds.csv", index=False)

    num_cols = ["DT_Macro_F1", "Rule_Macro_F1", "GNB_Macro_F1", "KNN_Macro_F1", "KMeans_ARI", "KMeans_Silhouette", "DBSCAN_Noise_Pct", "DBSCAN_ARI"]
    agg_mean = df_seeds.groupby(["Condition", "Outlier_Rate", "Outlier_Pct"])[num_cols].mean().reset_index()
    agg_std = df_seeds.groupby(["Condition", "Outlier_Rate", "Outlier_Pct"])[num_cols].std().reset_index()
    for col in num_cols:
        agg_mean[f"{col}_Std"] = agg_std[col]
    agg_mean.to_csv(f"{output_prefix}.csv", index=False)

    print(f"SRQ2 finished in {time.time()-t_start:.1f}s. Saved {output_prefix}.csv.", flush=True)
    return agg_mean


def plot_stress_test_outliers(df_res, output_prefix="results/figures/fig14_robustness_curve_outliers"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    for cond, style in [("Train-Only", "-"), ("Train+Test", "--")]:
        sub = df_res[df_res["Condition"] == cond].sort_values("Outlier_Pct")
        axes[0].plot(sub["Outlier_Pct"], sub["DT_Macro_F1"], marker="o", linestyle=style, label=f"Decision Tree ({cond})", color="#2980b9", lw=2)
        if "DT_Macro_F1_Std" in sub.columns and cond == "Train+Test":
            axes[0].fill_between(sub["Outlier_Pct"], sub["DT_Macro_F1"] - sub["DT_Macro_F1_Std"], sub["DT_Macro_F1"] + sub["DT_Macro_F1_Std"], color="#2980b9", alpha=0.1)

        axes[0].plot(sub["Outlier_Pct"], sub["GNB_Macro_F1"], marker="^", linestyle=style, label=f"Naive Bayes ({cond})", color="#27ae60", lw=1.8)
        axes[0].plot(sub["Outlier_Pct"], sub["KNN_Macro_F1"], marker="s", linestyle=style, label=f"k-NN ({cond})", color="#8e44ad", lw=1.8)
        axes[0].plot(sub["Outlier_Pct"], sub["Rule_Macro_F1"], marker="d", linestyle=style, label=f"Depth-4 Rule ({cond})", color="#e67e22", lw=1.5)

    axes[0].set_xlabel("Outlier Contamination Rate (%)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Classification Macro-F1", fontsize=10, fontweight="bold")
    axes[0].set_title("Classifier Macro-F1: Train-Only vs Train+Test Outliers", fontsize=11, fontweight="bold")
    axes[0].legend(loc="lower left", fontsize=8, frameon=True, ncol=2)
    axes[0].set_xticks([0, 5, 10, 20])

    sub_fl = df_res[df_res["Condition"] == "Train-Only"].sort_values("Outlier_Pct")
    axes[1].plot(sub_fl["Outlier_Pct"], sub_fl["KMeans_ARI"], marker="o", label="k-Means ARI", color="#c0392b", lw=2)
    if "KMeans_ARI_Std" in sub_fl.columns:
        axes[1].fill_between(sub_fl["Outlier_Pct"], sub_fl["KMeans_ARI"] - sub_fl["KMeans_ARI_Std"], sub_fl["KMeans_ARI"] + sub_fl["KMeans_ARI_Std"], color="#c0392b", alpha=0.12)

    ax1_twin = axes[1].twinx()
    ax1_twin.plot(sub_fl["Outlier_Pct"], sub_fl["DBSCAN_Noise_Pct"], marker="x", label="DBSCAN Noise %", color="#7f8c8d", lw=2, linestyle="--")
    axes[1].set_xlabel("Outlier Contamination Rate (%)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("k-Means Adjusted Rand Index", fontsize=10, fontweight="bold", color="#c0392b")
    ax1_twin.set_ylabel("DBSCAN Noise Fraction (%)", fontsize=10, fontweight="bold", color="#7f8c8d")
    axes[1].set_title("Unsupervised Cluster Recovery vs Contamination", fontsize=11, fontweight="bold")
    axes[1].set_xticks([0, 5, 10, 20])

    lines_1, labels_1 = axes[1].get_legend_handles_labels()
    lines_2, labels_2 = ax1_twin.get_legend_handles_labels()
    axes[1].legend(lines_1 + lines_2, labels_1 + labels_2, loc="center left", frameon=True)

    plt.tight_layout()
    plt.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.close()


def run_stress_test_scaling(df_clean, seeds=SEEDS, output_prefix="results/tables/stress_test_scaling"):
    features = [c for c in df_clean.columns if c != "Class"]
    all_seed_records = []

    print("\nStarting SRQ3 Scaling Stress Test across 10 seeds...", flush=True)
    t_start = time.time()

    scalers = {
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
        "Raw (Unscaled)": None
    }

    for s_idx, seed in enumerate(seeds):
        train_df, test_df = train_test_split(df_clean, test_size=0.20, stratify=df_clean["Class"], random_state=seed)
        X_tr = train_df[features].values.astype(float)
        y_tr = train_df["Class"].values
        X_te = test_df[features].values.astype(float)
        y_te = test_df["Class"].values
        X_fl = df_clean[features].values.astype(float)
        y_fl = df_clean["Class"].values

        rng = np.random.RandomState(seed + 300)
        X_tr_corrupt = X_tr.copy()
        X_fl_corrupt = X_fl.copy()
        X_te_corrupt = X_te.copy()

        n_tr = int(len(X_tr) * 0.10)
        idx_tr = rng.choice(len(X_tr), size=n_tr, replace=False)
        cols_tr = rng.choice(X_tr.shape[1], size=(n_tr, 3))
        tr_stds = np.std(X_tr, axis=0)
        for i, r_idx in enumerate(idx_tr):
            for c_idx in cols_tr[i]:
                X_tr_corrupt[r_idx, c_idx] += 8.0 * tr_stds[c_idx]

        n_fl = int(len(X_fl) * 0.10)
        idx_fl = rng.choice(len(X_fl), size=n_fl, replace=False)
        cols_fl = rng.choice(X_fl.shape[1], size=(n_fl, 3))
        fl_stds = np.std(X_fl, axis=0)
        for i, r_idx in enumerate(idx_fl):
            for c_idx in cols_fl[i]:
                X_fl_corrupt[r_idx, c_idx] += 8.0 * fl_stds[c_idx]

        n_te = int(len(X_te) * 0.10)
        idx_te = rng.choice(len(X_te), size=n_te, replace=False)
        cols_te = rng.choice(X_te.shape[1], size=(n_te, 3))
        for i, r_idx in enumerate(idx_te):
            for c_idx in cols_te[i]:
                X_te_corrupt[r_idx, c_idx] += 8.0 * tr_stds[c_idx]

        for s_name, sc in scalers.items():
            for condition, tr_data, te_data, fl_data in [
                ("Clean Baseline", X_tr, X_te, X_fl),
                ("10% Outliers", X_tr_corrupt, X_te_corrupt, X_fl_corrupt)
            ]:
                if sc is None:
                    X_tr_s = tr_data.copy()
                    X_te_s = te_data.copy()
                    X_fl_s = fl_data.copy()
                else:
                    sc_inst = sc.__class__()
                    X_tr_s = sc_inst.fit_transform(tr_data)
                    X_te_s = sc_inst.transform(te_data)
                    X_fl_s = sc_inst.fit_transform(fl_data)

                dt = DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=seed)
                dt.fit(X_tr_s, y_tr)

                rule = DecisionTreeClassifier(max_depth=4, random_state=seed)
                rule.fit(X_tr_s, y_tr)

                gnb = GaussianNB()
                gnb.fit(X_tr_s, y_tr)

                knn = KNeighborsClassifier(n_neighbors=7)
                knn.fit(X_tr_s, y_tr)

                km = KMeans(n_clusters=7, random_state=seed, n_init=10)
                km_labels = km.fit_predict(X_fl_s)
                km_ari = float(adjusted_rand_score(y_fl, km_labels))
                km_sil = float(silhouette_score(X_fl_s, km_labels, sample_size=3000, random_state=seed))

                all_seed_records.append({
                    "Seed": seed,
                    "Scaler": s_name,
                    "Condition": condition,
                    "DT_Macro_F1": float(f1_score(y_te, dt.predict(X_te_s), average="macro", zero_division=0)),
                    "Rule_Macro_F1": float(f1_score(y_te, rule.predict(X_te_s), average="macro", zero_division=0)),
                    "GNB_Macro_F1": float(f1_score(y_te, gnb.predict(X_te_s), average="macro", zero_division=0)),
                    "KNN_Macro_F1": float(f1_score(y_te, knn.predict(X_te_s), average="macro", zero_division=0)),
                    "KMeans_ARI": km_ari,
                    "KMeans_Silhouette": km_sil
                })

        print(f"  [Seed {seed} ({s_idx+1}/10)] completed.", flush=True)

    df_seeds = pd.DataFrame(all_seed_records)
    df_seeds.to_csv("results/tables/stress_test_scaling_seeds.csv", index=False)

    num_cols = ["DT_Macro_F1", "Rule_Macro_F1", "GNB_Macro_F1", "KNN_Macro_F1", "KMeans_ARI", "KMeans_Silhouette"]
    agg_mean = df_seeds.groupby(["Scaler", "Condition"])[num_cols].mean().reset_index()
    agg_std = df_seeds.groupby(["Scaler", "Condition"])[num_cols].std().reset_index()
    for col in num_cols:
        agg_mean[f"{col}_Std"] = agg_std[col]
    agg_mean.to_csv(f"{output_prefix}.csv", index=False)

    print(f"SRQ3 finished in {time.time()-t_start:.1f}s. Saved {output_prefix}.csv.", flush=True)
    return agg_mean


def plot_stress_test_scaling(df_res, output_prefix="results/figures/fig15_scaling_sensitivity_stress"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    scaler_order = ["StandardScaler", "MinMaxScaler", "RobustScaler", "Raw (Unscaled)"]
    clean_sub = df_res[df_res["Condition"] == "Clean Baseline"].set_index("Scaler").reindex(scaler_order).reset_index()
    corrupt_sub = df_res[df_res["Condition"] == "10% Outliers"].set_index("Scaler").reindex(scaler_order).reset_index()

    x_pos = np.arange(len(scaler_order))
    bar_width = 0.18

    axes[0].bar(x_pos - 1.5 * bar_width, clean_sub["KNN_Macro_F1"], yerr=clean_sub.get("KNN_Macro_F1_Std", None), capsize=3, width=bar_width, label="k-NN (Clean)", color="#8e44ad", alpha=0.9)
    axes[0].bar(x_pos - 0.5 * bar_width, corrupt_sub["KNN_Macro_F1"], yerr=corrupt_sub.get("KNN_Macro_F1_Std", None), capsize=3, width=bar_width, label="k-NN (10% Outliers)", color="#d2b4de", alpha=0.9, hatch="//")
    axes[0].bar(x_pos + 0.5 * bar_width, clean_sub["DT_Macro_F1"], yerr=clean_sub.get("DT_Macro_F1_Std", None), capsize=3, width=bar_width, label="Decision Tree (Clean)", color="#2980b9", alpha=0.9)
    axes[0].bar(x_pos + 1.5 * bar_width, corrupt_sub["DT_Macro_F1"], yerr=corrupt_sub.get("DT_Macro_F1_Std", None), capsize=3, width=bar_width, label="Decision Tree (10% Outliers)", color="#aed6f1", alpha=0.9, hatch="//")

    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(scaler_order, fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Macro-F1 Score", fontsize=10, fontweight="bold")
    axes[0].set_title("Classifier Sensitivity to Scaling (Clean vs 10% Outliers)", fontsize=11, fontweight="bold")
    axes[0].set_ylim(0, 1.18)
    axes[0].legend(loc="upper center", ncol=2, frameon=True, fontsize=8.5)

    axes[1].bar(x_pos - bar_width, clean_sub["KMeans_ARI"], yerr=clean_sub.get("KMeans_ARI_Std", None), capsize=3, width=bar_width * 0.9, label="k-Means ARI (Clean)", color="#c0392b", alpha=0.9)
    axes[1].bar(x_pos, corrupt_sub["KMeans_ARI"], yerr=corrupt_sub.get("KMeans_ARI_Std", None), capsize=3, width=bar_width * 0.9, label="k-Means ARI (10% Outliers)", color="#f5b7b1", alpha=0.9, hatch="//")
    axes[1].bar(x_pos + bar_width, clean_sub["KMeans_Silhouette"], yerr=clean_sub.get("KMeans_Silhouette_Std", None), capsize=3, width=bar_width * 0.9, label="k-Means Silhouette (Clean)", color="#16a085", alpha=0.9)

    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(scaler_order, fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Validation Metric", fontsize=10, fontweight="bold")
    axes[1].set_title("k-Means Clustering Under Different Scaling Regimes", fontsize=11, fontweight="bold")
    axes[1].set_ylim(-0.05, 0.8)
    axes[1].legend(loc="upper right", frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.close()


def run_stress_test_feature_reduction(df_clean, seeds=SEEDS, output_prefix="results/tables/stress_test_feature_reduction"):
    features = [c for c in df_clean.columns if c != "Class"]
    all_seed_records = []

    print("\nStarting SRQ4 Dimensionality & Feature Reduction Stress Test across 10 seeds...", flush=True)
    t_start = time.time()

    def compute_max_vif(X_df):
        scaler = StandardScaler()
        X_s = pd.DataFrame(scaler.fit_transform(X_df), columns=X_df.columns)
        vifs = []
        for col in X_df.columns:
            y_col = X_s[col]
            X_rest = X_s.drop(columns=[col])
            reg = LinearRegression().fit(X_rest, y_col)
            r2 = reg.score(X_rest, y_col)
            vifs.append(1.0 / (1.0 - r2) if r2 < 1.0 else 1e6)
        return float(np.max(vifs))

    for s_idx, seed in enumerate(seeds):
        train_df, test_df = train_test_split(df_clean, test_size=0.20, stratify=df_clean["Class"], random_state=seed)
        X_tr = train_df[features]
        y_tr = train_df["Class"].values
        X_te = test_df[features]
        y_te = test_df["Class"].values
        X_fl = df_clean[features]
        y_fl = df_clean["Class"].values

        scaler_full = StandardScaler()
        X_tr_std = scaler_full.fit_transform(X_tr)
        X_te_std = scaler_full.transform(X_te)
        X_fl_std = scaler_full.fit_transform(X_fl)

        # Train-only relevance ranking and pruning for this seed
        f_vals, _ = f_classif(X_tr, y_tr)
        mi_vals = mutual_info_classif(X_tr, y_tr, random_state=seed)
        f_ranks = pd.Series(f_vals, index=features).rank(ascending=False, method="min")
        mi_ranks = pd.Series(mi_vals, index=features).rank(ascending=False, method="min")
        comb_ranks = (f_ranks + mi_ranks) / 2.0
        rank_order = pd.DataFrame({"Feature": features, "Score": comb_ranks, "MI": mi_vals}).sort_values(by=["Score", "MI"], ascending=[True, False])["Feature"].tolist()

        corr_tr = X_tr.corr(method="pearson").abs()
        seed_corr_pruned = []
        for f in rank_order:
            if not any(corr_tr.loc[f, s] >= 0.90 for s in seed_corr_pruned):
                seed_corr_pruned.append(f)

        seed_vif_pruned = list(seed_corr_pruned)
        while len(seed_vif_pruned) > 1:
            sc_v = StandardScaler()
            X_v_s = pd.DataFrame(sc_v.fit_transform(X_tr[seed_vif_pruned]), columns=seed_vif_pruned)
            curr_vifs = {}
            for col in seed_vif_pruned:
                X_r = X_v_s.drop(columns=[col])
                r2 = LinearRegression().fit(X_r, X_v_s[col]).score(X_r, X_v_s[col])
                curr_vifs[col] = 1.0 / (1.0 - r2) if r2 < 1.0 else 1e6
            max_c = max(curr_vifs, key=curr_vifs.get)
            if curr_vifs[max_c] <= 10.0:
                break
            seed_vif_pruned.remove(max_c)

        vif_full_val = compute_max_vif(X_tr)
        vif_pruned_val = compute_max_vif(X_tr[seed_vif_pruned])

        scaler_sel = StandardScaler()
        X_tr_sel = scaler_sel.fit_transform(X_tr[seed_vif_pruned])
        X_te_sel = scaler_sel.transform(X_te[seed_vif_pruned])
        X_fl_sel = scaler_sel.fit_transform(X_fl[seed_vif_pruned])

        pca4 = PCA(n_components=4, random_state=seed)
        X_tr_pca4 = pca4.fit_transform(X_tr_std)
        X_te_pca4 = pca4.transform(X_te_std)
        X_fl_pca4 = pca4.fit_transform(X_fl_std)

        pca2 = PCA(n_components=2, random_state=seed)
        X_tr_pca2 = pca2.fit_transform(X_tr_std)
        X_te_pca2 = pca2.transform(X_te_std)
        X_fl_pca2 = pca2.fit_transform(X_fl_std)

        subsets = [
            ("16 Full Features", 16, X_tr_std, X_te_std, X_fl_std, vif_full_val),
            ("VIF<=10 Pruned", len(seed_vif_pruned), X_tr_sel, X_te_sel, X_fl_sel, vif_pruned_val),
            ("PCA 4 Components", 4, X_tr_pca4, X_te_pca4, X_fl_pca4, 1.0),
            ("PCA 2 Components", 2, X_tr_pca2, X_te_pca2, X_fl_pca2, 1.0),
        ]

        for s_name, n_dims, tr_data, te_data, fl_data, max_vif in subsets:
            dt = DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=seed)
            dt.fit(tr_data, y_tr)

            rule = DecisionTreeClassifier(max_depth=4, random_state=seed)
            rule.fit(tr_data, y_tr)

            gnb = GaussianNB()
            gnb.fit(tr_data, y_tr)

            knn = KNeighborsClassifier(n_neighbors=7)
            knn.fit(tr_data, y_tr)

            km = KMeans(n_clusters=7, random_state=seed, n_init=10)
            km_labels = km.fit_predict(fl_data)
            km_ari = float(adjusted_rand_score(y_fl, km_labels))
            km_sil = float(silhouette_score(fl_data, km_labels, sample_size=3000, random_state=seed))

            all_seed_records.append({
                "Seed": seed,
                "Feature_Set": s_name,
                "Dimensions": n_dims,
                "Max_VIF": max_vif,
                "DT_Macro_F1": float(f1_score(y_te, dt.predict(te_data), average="macro", zero_division=0)),
                "Rule_Macro_F1": float(f1_score(y_te, rule.predict(te_data), average="macro", zero_division=0)),
                "GNB_Macro_F1": float(f1_score(y_te, gnb.predict(te_data), average="macro", zero_division=0)),
                "KNN_Macro_F1": float(f1_score(y_te, knn.predict(te_data), average="macro", zero_division=0)),
                "KMeans_ARI": km_ari,
                "KMeans_Silhouette": km_sil
            })

        print(f"  [Seed {seed} ({s_idx+1}/10)] completed.", flush=True)

    df_seeds = pd.DataFrame(all_seed_records)
    df_seeds.to_csv("results/tables/stress_test_feature_reduction_seeds.csv", index=False)

    num_cols = ["DT_Macro_F1", "Rule_Macro_F1", "GNB_Macro_F1", "KNN_Macro_F1", "KMeans_ARI", "KMeans_Silhouette", "Max_VIF"]
    agg_mean = df_seeds.groupby(["Feature_Set", "Dimensions"])[num_cols].mean().reset_index()
    agg_std = df_seeds.groupby(["Feature_Set", "Dimensions"])[num_cols].std().reset_index()
    for col in num_cols:
        agg_mean[f"{col}_Std"] = agg_std[col]

    order_map = {"16 Full Features": 0, "VIF<=10 Pruned": 1, "PCA 4 Components": 2, "PCA 2 Components": 3}
    agg_mean["SortOrder"] = agg_mean["Feature_Set"].map(order_map)
    agg_mean = agg_mean.sort_values("SortOrder").drop(columns=["SortOrder"]).reset_index(drop=True)
    agg_mean.to_csv(f"{output_prefix}.csv", index=False)

    print(f"SRQ4 finished in {time.time()-t_start:.1f}s. Saved {output_prefix}.csv.", flush=True)
    return agg_mean


def plot_stress_test_feature_reduction(df_res, output_prefix="results/figures/fig16_feature_reduction_stress"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    sets = df_res["Feature_Set"].tolist()
    dims = df_res["Dimensions"].tolist()
    display_labels = [
        f"{int(d)}-Feature\nVIF<=10 Pruned" if "VIF" in s else s.replace(" Full ", "\nFull ").replace("PCA 4 ", "PCA 4\n").replace("PCA 2 ", "PCA 2\n")
        for s, d in zip(sets, dims)
    ]
    x_pos = np.arange(len(sets))
    bar_width = 0.20

    axes[0].bar(x_pos - 1.5 * bar_width, df_res["DT_Macro_F1"], yerr=df_res.get("DT_Macro_F1_Std", None), capsize=3, width=bar_width, label="Decision Tree", color="#2980b9", alpha=0.9)
    axes[0].bar(x_pos - 0.5 * bar_width, df_res["KNN_Macro_F1"], yerr=df_res.get("KNN_Macro_F1_Std", None), capsize=3, width=bar_width, label="k-NN (k=7)", color="#8e44ad", alpha=0.9)
    axes[0].bar(x_pos + 0.5 * bar_width, df_res["GNB_Macro_F1"], yerr=df_res.get("GNB_Macro_F1_Std", None), capsize=3, width=bar_width, label="Naive Bayes", color="#27ae60", alpha=0.9)
    axes[0].bar(x_pos + 1.5 * bar_width, df_res["Rule_Macro_F1"], yerr=df_res.get("Rule_Macro_F1_Std", None), capsize=3, width=bar_width, label="Depth-4 Rule", color="#e67e22", alpha=0.9)

    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(display_labels, fontsize=9.5, fontweight="bold")
    axes[0].set_ylabel("Macro-F1 Score", fontsize=10, fontweight="bold")
    axes[0].set_title("Classifier Macro-F1 Across Feature Representations (10-Seed Mean +/- 1SD)", fontsize=11, fontweight="bold")
    axes[0].set_ylim(0, 1.18)
    axes[0].legend(loc="upper center", ncol=2, frameon=True, fontsize=8.5)

    axes[1].plot(x_pos, df_res["KMeans_ARI"], marker="o", color="#c0392b", linewidth=2.2, markersize=7, label="k-Means ARI")
    if "KMeans_ARI_Std" in df_res.columns:
        axes[1].fill_between(x_pos, df_res["KMeans_ARI"] - df_res["KMeans_ARI_Std"], df_res["KMeans_ARI"] + df_res["KMeans_ARI_Std"], color="#c0392b", alpha=0.15)

    axes[1].plot(x_pos, df_res["KMeans_Silhouette"], marker="s", color="#16a085", linewidth=2.2, markersize=7, label="k-Means Silhouette")
    if "KMeans_Silhouette_Std" in df_res.columns:
        axes[1].fill_between(x_pos, df_res["KMeans_Silhouette"] - df_res["KMeans_Silhouette_Std"], df_res["KMeans_Silhouette"] + df_res["KMeans_Silhouette_Std"], color="#16a085", alpha=0.15)

    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(display_labels, fontsize=9.5, fontweight="bold")
    axes[1].set_ylabel("Clustering Validation Metric", fontsize=10, fontweight="bold")
    axes[1].set_title("k-Means Recovery vs Feature Space Compression (10-Seed Mean +/- 1SD)", fontsize=11, fontweight="bold")
    axes[1].set_ylim(-0.05, 0.78)
    axes[1].legend(loc="lower left", frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.close()


def build_master_comparative_table(clf_comp, miss_df, out_df, scal_df, feat_df):
    clean_row = miss_df[(miss_df["Missing_Fraction"] == 0.0) & (miss_df["Imputer"] == "Median")].iloc[0]
    clean_dt = float(clean_row["DT_Macro_F1"])
    clean_rule = float(clean_row["Rule_Macro_F1"])
    clean_gnb = float(clean_row["GNB_Macro_F1"])
    clean_knn = float(clean_row["KNN_Macro_F1"])

    miss_dt_drop = clean_dt - float(miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "Median")]["DT_Macro_F1"].values[0])
    miss_rule_drop = clean_rule - float(miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "Median")]["Rule_Macro_F1"].values[0])
    miss_gnb_drop = clean_gnb - float(miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "Median")]["GNB_Macro_F1"].values[0])
    miss_knn_drop = clean_knn - float(miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "Median")]["KNN_Macro_F1"].values[0])

    miss_dt_drop_knn = clean_dt - float(miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "KNN")]["DT_Macro_F1"].values[0])
    miss_rule_drop_knn = clean_rule - float(miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "KNN")]["Rule_Macro_F1"].values[0])
    miss_gnb_drop_knn = clean_gnb - float(miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "KNN")]["GNB_Macro_F1"].values[0])
    miss_knn_drop_knn = clean_knn - float(miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "KNN")]["KNN_Macro_F1"].values[0])

    out_tt = out_df[out_df["Condition"] == "Train+Test"] if "Condition" in out_df.columns else out_df
    out_to = out_df[out_df["Condition"] == "Train-Only"] if "Condition" in out_df.columns else out_df

    out_dt_drop_tt = clean_dt - float(out_tt[out_tt["Outlier_Rate"] == 0.20]["DT_Macro_F1"].values[0])
    out_rule_drop_tt = clean_rule - float(out_tt[out_tt["Outlier_Rate"] == 0.20]["Rule_Macro_F1"].values[0])
    out_gnb_drop_tt = clean_gnb - float(out_tt[out_tt["Outlier_Rate"] == 0.20]["GNB_Macro_F1"].values[0])
    out_knn_drop_tt = clean_knn - float(out_tt[out_tt["Outlier_Rate"] == 0.20]["KNN_Macro_F1"].values[0])

    out_dt_drop_to = clean_dt - float(out_to[out_to["Outlier_Rate"] == 0.20]["DT_Macro_F1"].values[0])
    out_rule_drop_to = clean_rule - float(out_to[out_to["Outlier_Rate"] == 0.20]["Rule_Macro_F1"].values[0])
    out_gnb_drop_to = clean_gnb - float(out_to[out_to["Outlier_Rate"] == 0.20]["GNB_Macro_F1"].values[0])
    out_knn_drop_to = clean_knn - float(out_to[out_to["Outlier_Rate"] == 0.20]["KNN_Macro_F1"].values[0])

    raw_clean_scal = scal_df[scal_df["Condition"] == "Clean Baseline"]
    scal_dt_raw_drop = clean_dt - float(raw_clean_scal[raw_clean_scal["Scaler"] == "Raw (Unscaled)"]["DT_Macro_F1"].values[0])
    scal_rule_raw_drop = clean_rule - float(raw_clean_scal[raw_clean_scal["Scaler"] == "Raw (Unscaled)"]["Rule_Macro_F1"].values[0])
    scal_gnb_raw_drop = clean_gnb - float(raw_clean_scal[raw_clean_scal["Scaler"] == "Raw (Unscaled)"]["GNB_Macro_F1"].values[0])
    scal_knn_raw_drop = clean_knn - float(raw_clean_scal[raw_clean_scal["Scaler"] == "Raw (Unscaled)"]["KNN_Macro_F1"].values[0])

    pruned_row = feat_df[feat_df["Feature_Set"] == "VIF<=10 Pruned"].iloc[0]
    feat_dt_diff = float(pruned_row["DT_Macro_F1"]) - clean_dt
    feat_rule_diff = float(pruned_row["Rule_Macro_F1"]) - clean_rule
    feat_gnb_diff = float(pruned_row["GNB_Macro_F1"]) - clean_gnb
    feat_knn_diff = float(pruned_row["KNN_Macro_F1"]) - clean_knn

    master_records = [
        {
            "Model_Algorithm": "Decision Tree (Tuned)",
            "Paradigm": "Axis-Aligned Tree",
            "Clean_Baseline_Macro_F1": clean_dt,
            "Drop_at_30pct_MCAR_Median": miss_dt_drop,
            "Drop_at_30pct_MCAR_KNN": miss_dt_drop_knn,
            "Drop_at_20pct_Outliers_TrainOnly": out_dt_drop_to,
            "Drop_at_20pct_Outliers_TrainTest": out_dt_drop_tt,
            "Raw_Scale_Distortion_Drop": scal_dt_raw_drop,
            "Pruned_VIF10_Diff": feat_dt_diff,
            "Primary_Vulnerability": "Variance under severe missingness",
            "Optimal_Stress_Condition": "Scale-invariant, outlier-resilient pipelines"
        },
        {
            "Model_Algorithm": "Depth-4 Tree Rule Extraction",
            "Paradigm": "Interpretable Tree",
            "Clean_Baseline_Macro_F1": clean_rule,
            "Drop_at_30pct_MCAR_Median": miss_rule_drop,
            "Drop_at_30pct_MCAR_KNN": miss_rule_drop_knn,
            "Drop_at_20pct_Outliers_TrainOnly": out_rule_drop_to,
            "Drop_at_20pct_Outliers_TrainTest": out_rule_drop_tt,
            "Raw_Scale_Distortion_Drop": scal_rule_raw_drop,
            "Pruned_VIF10_Diff": feat_rule_diff,
            "Primary_Vulnerability": "Zero recall on overlapping minority classes (BARBUNYA)",
            "Optimal_Stress_Condition": "Fast transparent gating"
        },
        {
            "Model_Algorithm": "Gaussian Naive Bayes",
            "Paradigm": "Generative Probabilistic",
            "Clean_Baseline_Macro_F1": clean_gnb,
            "Drop_at_30pct_MCAR_Median": miss_gnb_drop,
            "Drop_at_30pct_MCAR_KNN": miss_gnb_drop_knn,
            "Drop_at_20pct_Outliers_TrainOnly": out_gnb_drop_to,
            "Drop_at_20pct_Outliers_TrainTest": out_gnb_drop_tt,
            "Raw_Scale_Distortion_Drop": scal_gnb_raw_drop,
            "Pruned_VIF10_Diff": feat_gnb_diff,
            "Primary_Vulnerability": "Variance inflation under outliers",
            "Optimal_Stress_Condition": "VIF-pruned features and MCAR missingness"
        },
        {
            "Model_Algorithm": "k-Nearest Neighbors (k=7)",
            "Paradigm": "Instance-Based Nonparametric",
            "Clean_Baseline_Macro_F1": clean_knn,
            "Drop_at_30pct_MCAR_Median": miss_knn_drop,
            "Drop_at_30pct_MCAR_KNN": miss_knn_drop_knn,
            "Drop_at_20pct_Outliers_TrainOnly": out_knn_drop_to,
            "Drop_at_20pct_Outliers_TrainTest": out_knn_drop_tt,
            "Raw_Scale_Distortion_Drop": scal_knn_raw_drop,
            "Pruned_VIF10_Diff": feat_knn_diff,
            "Primary_Vulnerability": "Unscaled distances and test-time spikes",
            "Optimal_Stress_Condition": "Clean normalized metric spaces"
        },
    ]
    master_df = pd.DataFrame(master_records)
    master_df.to_csv("results/tables/master_comparative_analysis.csv", index=False)
    return master_df


def merge_metrics_summary(dist_metrics, sweep_df, clust_comp_df, clust_metrics,
                          clf_comp_df, clf_metrics, car_count,
                          miss_df, out_df, scal_df, feat_df, master_df,
                          output_path="results/tables/metrics_summary.json"):
    with open(output_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    clean_row = miss_df[(miss_df["Missing_Fraction"] == 0.0) & (miss_df["Imputer"] == "Median")].iloc[0]
    clean_dt = float(clean_row["DT_Macro_F1"])
    clean_gnb = float(clean_row["GNB_Macro_F1"])
    clean_knn = float(clean_row["KNN_Macro_F1"])

    out_tt = out_df[out_df["Condition"] == "Train+Test"] if "Condition" in out_df.columns else out_df
    out_to = out_df[out_df["Condition"] == "Train-Only"] if "Condition" in out_df.columns else out_df
    raw_clean_scal = scal_df[scal_df["Condition"] == "Clean Baseline"]

    paired_summary = {}
    paired_path = "results/tables/stress_test_missing_paired_diff.csv"
    if os.path.exists(paired_path):
        p_df = pd.read_csv(paired_path)
        for frac, grp in p_df.groupby("Missing_Fraction"):
            paired_summary[f"{int(frac*100)}pct"] = {
                "dt_diff_mean": float(grp["DT_Diff_Median_minus_KNN"].mean()),
                "dt_diff_std": float(grp["DT_Diff_Median_minus_KNN"].std()),
                "dt_knn_wins_out_of_10": int((grp["DT_Diff_Median_minus_KNN"] < 0).sum()),
                "knn_diff_mean": float(grp["KNN_Diff_Median_minus_KNN"].mean()),
                "knn_diff_std": float(grp["KNN_Diff_Median_minus_KNN"].std()),
                "knn_knn_wins_out_of_10": int((grp["KNN_Diff_Median_minus_KNN"] < 0).sum()),
                "kmeans_ari_diff_mean": float(grp["KMeans_ARI_Diff_Median_minus_KNN"].mean()),
                "kmeans_ari_diff_std": float(grp["KMeans_ARI_Diff_Median_minus_KNN"].std()),
                "kmeans_knn_wins_out_of_10": int((grp["KMeans_ARI_Diff_Median_minus_KNN"] < 0).sum()),
            }

    pruned_row = feat_df[feat_df["Feature_Set"] == "VIF<=10 Pruned"].iloc[0]

    summary["stress_test_evaluation"] = {
        "seeds_evaluated": SEEDS,
        "seeds_count": len(SEEDS),
        "graceful_f1_drop_threshold": GRACEFUL_F1_DROP_THRESHOLD,
        "distance_metrics": dist_metrics,
        "clustering": clust_metrics,
        "classification": clf_metrics,
        "association_rules_mined_count": car_count,
        "srq1_missing_data": {
            "clean_baseline_dt_f1": clean_dt,
            "median_30pct_dt_f1": float(miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "Median")]["DT_Macro_F1"].values[0]),
            "knn_30pct_dt_f1": float(miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "KNN")]["DT_Macro_F1"].values[0]),
            "median_drop_at_30pct": float(clean_dt - miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "Median")]["DT_Macro_F1"].values[0]),
            "knn_drop_at_30pct": float(clean_dt - miss_df[(miss_df["Missing_Fraction"] == 0.30) & (miss_df["Imputer"] == "KNN")]["DT_Macro_F1"].values[0]),
            "dt_f1_drop_at_5pct_median": float(clean_dt - miss_df[(miss_df["Missing_Fraction"] == 0.05) & (miss_df["Imputer"] == "Median")]["DT_Macro_F1"].values[0]),
            "dt_f1_drop_at_10pct_median": float(clean_dt - miss_df[(miss_df["Missing_Fraction"] == 0.10) & (miss_df["Imputer"] == "Median")]["DT_Macro_F1"].values[0]),
            "dt_f1_drop_at_20pct_median": float(clean_dt - miss_df[(miss_df["Missing_Fraction"] == 0.20) & (miss_df["Imputer"] == "Median")]["DT_Macro_F1"].values[0]),
            "dt_f1_drop_at_20pct_knn": float(clean_dt - miss_df[(miss_df["Missing_Fraction"] == 0.20) & (miss_df["Imputer"] == "KNN")]["DT_Macro_F1"].values[0]),
            "paired_diff_summary": paired_summary,
            "summary_table": miss_df.to_dict(orient="records")
        },
        "srq2_outliers": {
            "dt_drop_at_20pct_train_only": float(clean_dt - out_to[out_to["Outlier_Rate"] == 0.20]["DT_Macro_F1"].values[0]),
            "dt_drop_at_20pct_train_test": float(clean_dt - out_tt[out_tt["Outlier_Rate"] == 0.20]["DT_Macro_F1"].values[0]),
            "knn_drop_at_20pct_train_only": float(clean_knn - out_to[out_to["Outlier_Rate"] == 0.20]["KNN_Macro_F1"].values[0]),
            "knn_drop_at_20pct_train_test": float(clean_knn - out_tt[out_tt["Outlier_Rate"] == 0.20]["KNN_Macro_F1"].values[0]),
            "gnb_drop_at_20pct_train_only": float(clean_gnb - out_to[out_to["Outlier_Rate"] == 0.20]["GNB_Macro_F1"].values[0]),
            "gnb_drop_at_20pct_train_test": float(clean_gnb - out_tt[out_tt["Outlier_Rate"] == 0.20]["GNB_Macro_F1"].values[0]),
            "dbscan_noise_at_20pct": float(out_to[out_to["Outlier_Rate"] == 0.20]["DBSCAN_Noise_Pct"].values[0]),
            "summary_table": out_df.to_dict(orient="records")
        },
        "srq3_scaling": {
            "knn_raw_unscaled_f1": float(raw_clean_scal[raw_clean_scal["Scaler"] == "Raw (Unscaled)"]["KNN_Macro_F1"].values[0]),
            "knn_std_f1": float(raw_clean_scal[raw_clean_scal["Scaler"] == "StandardScaler"]["KNN_Macro_F1"].values[0]),
            "dt_raw_unscaled_f1": float(raw_clean_scal[raw_clean_scal["Scaler"] == "Raw (Unscaled)"]["DT_Macro_F1"].values[0]),
            "dt_std_f1": float(raw_clean_scal[raw_clean_scal["Scaler"] == "StandardScaler"]["DT_Macro_F1"].values[0]),
            "summary_table": scal_df.to_dict(orient="records")
        },
        "srq4_feature_reduction": {
            "full_16_max_vif": float(feat_df[feat_df["Feature_Set"] == "16 Full Features"]["Max_VIF"].values[0]),
            "pruned_vif10_dims": int(round(float(pruned_row["Dimensions"]))),
            "pruned_vif10_max_vif": float(pruned_row["Max_VIF"]),
            "dt_f1_diff_pruned": float(pruned_row["DT_Macro_F1"]) - clean_dt,
            "knn_f1_diff_pruned": float(pruned_row["KNN_Macro_F1"]) - clean_knn,
            "gnb_f1_diff_pruned": float(pruned_row["GNB_Macro_F1"]) - clean_gnb,
            "kmeans_ari_diff_pruned": float(pruned_row["KMeans_ARI"]) - float(feat_df[feat_df["Feature_Set"] == "16 Full Features"]["KMeans_ARI"].values[0]),
            "summary_table": feat_df.to_dict(orient="records")
        },
        "master_comparative_table": master_df.to_dict(orient="records")
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    return summary
