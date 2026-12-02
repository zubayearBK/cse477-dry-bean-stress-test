import os
import sys
import time
import json

sys.path.insert(0, os.path.abspath("."))
from src import analysis
from src import stress_tests as st

def main():
    print("=" * 80)
    print("CSE477 Group 10: Complete Data Mining Pipeline Execution")
    print("=" * 80)
    t_start = time.time()

    metrics_path = "results/tables/metrics_summary.json"
    if os.path.exists(metrics_path):
        os.remove(metrics_path)
        print(f"Removed stale {metrics_path}.")

    # 1. Run Stages 1-7 in analysis.py
    print("\n>>> Running Stages 1-7 (Data Quality, EDA, Multicollinearity, PCA)...")
    analysis.run_pipeline()

    # Load cleaned dataset for Stages 8-13
    df_clean = analysis.load_dataset()
    df_clean = analysis.clean_dataset(df_clean)
    features = [c for c in df_clean.columns if c != "Class"]

    # 2. Stage 8: Distance & Similarity Analysis (Figure 08)
    print("\n>>> Running Stage 8: Distance and Similarity Analysis...")
    dist_comp_df, dist_metrics = st.analyze_similarity_and_distances(df_clean, k=10, random_state=42)
    st.plot_similarity_distance_comparison(dist_comp_df, dist_metrics, output_prefix="results/figures/fig08_similarity_distance_comparison")
    print("  Saved fig08_similarity_distance_comparison.{png,pdf} and distance_similarity_comparison.csv")

    # 3. Stage 9: Clustering Analysis & Sweep (Figure 09, 09b, 10)
    print("\n>>> Running Stage 9: Clustering Analysis...")
    scaler = analysis.StandardScaler()
    X_std = scaler.fit_transform(df_clean[features].values)
    y_true = df_clean["Class"].values

    sweep_df = st.run_kmeans_sweep(X_std, y_true, k_range=range(2, 11), random_state=42)
    st.plot_kmeans_elbow_silhouette(sweep_df, output_prefix="results/figures/fig09_kmeans_elbow_silhouette")
    print("  Saved fig09_kmeans_elbow_silhouette.{png,pdf} and kmeans_sweep_metrics.csv")

    db_grid_df = st.run_dbscan_analysis_and_grid(
        df_clean, features=features,
        output_table_path="results/tables/dbscan_grid_search.csv",
        output_fig_path="results/figures/fig09b_dbscan_kdistance_and_grid.png"
    )
    print("  Saved fig09b_dbscan_kdistance_and_grid.{png,pdf} and dbscan_grid_search.csv")

    comp_df, km_labels, hier_labels, hier_idx, db_labels, contingency, clust_metrics = st.run_clustering_comparison(
        X_std, y_true, df_clean, random_state=42
    )
    pca_2d = analysis.PCA(n_components=2, random_state=42)
    X_pca_2d = pca_2d.fit_transform(X_std)
    st.plot_clustering_comparison_pca(
        X_pca_2d, y_true, km_labels, hier_labels, hier_idx, db_labels, contingency,
        output_prefix="results/figures/fig10_clustering_comparison_pca"
    )
    print("  Saved fig10_clustering_comparison_pca.{png,pdf} and clustering_comparison.csv")

    # 4. Stage 10: Classification Benchmarks (Figure 11)
    print("\n>>> Running Stage 10: Supervised Classification Benchmarks...")
    train_df, test_df = analysis.train_test_split(
        df_clean, test_size=0.20, stratify=df_clean["Class"], random_state=42
    )
    clf_comp, per_class_df, models, rule_text, scaler_clf, X_test_std, clf_metrics = st.train_and_evaluate_classifiers(
        train_df[features], test_df[features], train_df["Class"], test_df["Class"], random_state=42
    )
    st.plot_classification_results(
        models, X_test_std, test_df["Class"].values, sorted(list(test_df["Class"].unique())), per_class_df,
        output_prefix="results/figures/fig11_classification_confusion_matrices"
    )
    print("  Saved fig11_classification_confusion_matrices.{png,pdf} and classification tables")

    # 5. Stage 11: Association Rule Mining (Figure 12)
    print("\n>>> Running Stage 11: Morphological Association Rule Mining...")
    car_rules, car_count = st.mine_morphological_association_rules(df_clean, min_support=0.02, min_confidence=0.30)
    st.plot_association_rules(car_rules, output_prefix="results/figures/fig12_association_rules_scatter")
    print("  Saved fig12_association_rules_scatter.{png,pdf} and morphological_association_rules.csv")

    # 6. Stage 12: Stress-Test Robustness Experiments (Figures 13-16, 10 Seeds)
    print("\n>>> Running Stage 12: Multi-Dimensional Stress Tests (10 Seeds)...")
    miss_df = st.run_stress_test_missing_data(df_clean, fractions=[0.0, 0.05, 0.10, 0.20, 0.30], seeds=st.SEEDS)
    st.plot_stress_test_missing_data(miss_df, output_prefix="results/figures/fig13_robustness_curve_missing_data")
    print("  Saved fig13_robustness_curve_missing_data.{png,pdf}")

    out_df = st.run_stress_test_outliers(df_clean, rates=[0.0, 0.05, 0.10, 0.20], seeds=st.SEEDS)
    st.plot_stress_test_outliers(out_df, output_prefix="results/figures/fig14_robustness_curve_outliers")
    print("  Saved fig14_robustness_curve_outliers.{png,pdf}")

    scal_df = st.run_stress_test_scaling(df_clean, seeds=st.SEEDS)
    st.plot_stress_test_scaling(scal_df, output_prefix="results/figures/fig15_scaling_sensitivity_stress")
    print("  Saved fig15_scaling_sensitivity_stress.{png,pdf}")

    feat_df = st.run_stress_test_feature_reduction(df_clean, seeds=st.SEEDS)
    st.plot_stress_test_feature_reduction(feat_df, output_prefix="results/figures/fig16_feature_reduction_stress")
    print("  Saved fig16_feature_reduction_stress.{png,pdf}")

    # 7. Stage 13: Master Synthesis & Comparative Table
    print("\n>>> Running Stage 13: Master Synthesis...")
    master_df = st.build_master_comparative_table(clf_comp, miss_df, out_df, scal_df, feat_df)
    st.merge_metrics_summary(
        dist_metrics, sweep_df, comp_df, clust_metrics,
        clf_comp, clf_metrics, car_count,
        miss_df, out_df, scal_df, feat_df, master_df,
        output_path="results/tables/metrics_summary.json"
    )
    print("  Saved master_comparative_analysis.csv and updated metrics_summary.json")

    t_end = time.time()
    print("\n" + "=" * 80)
    print(f"Full Pipeline Finished Successfully in {t_end - t_start:.2f}s!")
    print("=" * 80)

if __name__ == "__main__":
    main()
