# Surviving Imperfect Data: A Multi-Dimensional Robustness Stress Test of Data Mining Pipelines on Morphological Dry Bean Features

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4+-orange.svg)](https://scikit-learn.org/)
[![UCI Dataset](https://img.shields.io/badge/UCI-Dry%20Bean%20Dataset-green.svg)](https://doi.org/10.24432/C50S4B)
[![East West University](https://img.shields.io/badge/East%20West%20University-CSE477-red.svg)](https://www.ewubd.edu/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zubayearBK/cse477-dry-bean-stress-test/blob/main/notebooks/project_analysis.ipynb)

---

## Academic and Course Metadata

| Field | Details |
| :--- | :--- |
| **Institution** | East West University, Department of Computer Science and Engineering |
| **Course** | **CSE477: Data Mining** |
| **Semester and Section** | Fall 2026 \| **Section: 4** |
| **Instructor** | **Sanzana Karim Lora**, Lecturer, Department of Computer Science and Engineering |
| **Assigned Group Theme** | **Group 10: "The Data Mining Stress Test"** (*How Much Can a Data-Mining Model Survive?*) |
| **Research Title** | *Surviving Imperfect Data: A Multi-Dimensional Robustness Stress Test of Data Mining Pipelines on Morphological Dry Bean Features* |
| **Submitted By** | **Syed Zubayear Bin Khaled** (ID: `2023-2-60-107`) <br> **Md. Arifur Rahman Shihab** (ID: `2023-2-60-176`) |
| **GitHub Repository** | [https://github.com/zubayearBK/cse477-dry-bean-stress-test](https://github.com/zubayearBK/cse477-dry-bean-stress-test) |

---

## Research Overview

Standard data mining benchmarks prioritize classification accuracy on pristine laboratory data, whereas industrial agricultural sorting equipment faces sensor drift, missing telemetry, dust, and occasional measurement spikes. Using the UCI Dry Bean dataset ($N = 13{,}611$ raw instances, cleaned to $N = 13{,}543$ across $7$ cultivars) as a clean baseline ($100\%$ data quality), this project measures how distance metrics, clustering algorithms, supervised classifiers, and dimensionality reduction degrade across **10 independent random seeds (`42..51`)**.

---

## Architectural and Experimental Frameworks

### 1. End-to-End Data Mining Pipeline

```mermaid
flowchart TD
    A["Raw UCI Dry Bean Dataset (13,611 rows, 16 features)"] --> B["6-Dimension Data Quality Audit & Programmatic Bounds"]
    B --> C["Deduplication (68 HOROZ duplicates removed -> 13,543 rows)"]
    C --> D["Stratified 80/20 Split (10,834 Train / 2,709 Test)"]
    D --> E["Scaling Regimes (Raw vs Standard vs MinMax vs Robust)"]
    D --> F["Train-Only Relevance & VIF<=10 Pruning (VIF 312,245 -> 6.45) & PCA (95.04%)"]
    E & F --> G["Core Mining Pipelines"]
    G --> H1["Similarity: L2 vs L1 vs Cosine (k=10)"]
    G --> H2["Full-Data Clustering (N=13,543): k-Means, Ward & DBSCAN + k-Distance Grid"]
    G --> H3["Classification: Tuned DT, Depth-4 Tree Rule Extraction, GaussianNB & k-NN"]
    G --> H4["Association Mining: FP-Growth (max_len=4, 8,508 CARs)"]
    H1 & H2 & H3 & H4 --> I["10-Seed Multi-Axis Stress Tests (Seeds 42..51)"]
    I --> J["Robustness Curves & Overleaf LaTeX Report"]
```

### 2. 10-Seed Stress-Test Experimental Design (SRQ1 to SRQ4)

```mermaid
flowchart LR
    Base["10-Seed Baseline (Seeds 42..51)"] --> ST1["SRQ1: Paired MCAR Missingness<br/>(0%, 5%, 10%, 20%, 30%<br/>Median vs Full-Donor Standardized k-NN)<br/>Graceful Cutoff: <= 0.02 F1 Drop"]
    Base --> ST2["SRQ2: Dual +8-Sigma Outlier Regimes<br/>(0%, 5%, 10%, 20% rows corrupted)<br/>Train-Only vs Train+Test Sensor Spikes"]
    Base --> ST3["SRQ3: Normalization Sensitivity<br/>(Raw vs Standard vs MinMax vs Robust<br/>Clean vs 10% Train+Test Outliers)"]
    Base --> ST4["SRQ4: Dimensionality Stress<br/>(16 Features vs Train-Only Pruned 7 [VIF<=10] vs<br/>PCA-4 vs PCA-2)"]
    ST1 & ST2 & ST3 & ST4 --> Synthesis["Mean +/- SD Curves & Master Comparative Matrix"]
```

---

## Visual Gallery of Robustness Curves

All curves report **10-seed `mean +/- SD`** across stratified splits and corruption draws:

| SRQ1: Missing Data MCAR (Paired Masks) | SRQ2: Outlier Corruption (Train-Only vs Train+Test) |
| :---: | :---: |
| <img src="results/figures/fig13_robustness_curve_missing_data.png" alt="Missing Data Robustness" width="450"/> | <img src="results/figures/fig14_robustness_curve_outliers.png" alt="Outlier Robustness" width="450"/> |
| *Paired-mask MCAR curves against the `0.02` F1 drop limit: full-donor k-NN wins in 10/10 paired seeds and stays graceful through 20% MCAR (`-0.0120`), while Median crosses between 10% and 20%.* | *Decision Trees survive 20% Train+Test spikes (`-0.0145`), whereas k-NN drops `-0.1436` under test spikes and k-Means ARI falls from `0.6672` to `0.2534`.* |
| **SRQ3: Normalization Sensitivity** | **SRQ4: Dimensionality and Collinearity Stress** |
| <img src="results/figures/fig15_scaling_sensitivity_stress.png" alt="Scaling Sensitivity" width="450"/> | <img src="results/figures/fig16_feature_reduction_stress.png" alt="Feature Reduction" width="450"/> |
| *Unscaled inputs cut k-NN Macro-F1 by `-0.2121` (`0.9326` to `0.7205`); clean RobustScaler yields peak k-Means ARI (`0.6772`).* | *Two-stage pruning (`VIF <= 10`, 7 features) cuts mean max VIF (`313,597` to `6.21`) and raises Gaussian Naive Bayes by `+0.0152` F1.* |

---

## Master Comparative Performance Matrix (10-Seed Mean)

| Model Algorithm | Paradigm | Clean F1 | 30% MCAR (Med) | 30% MCAR (KNN) | 20% Out. (Train-Only) | 20% Out. (Train+Test) | Raw Scale Drop | Pruned-7 Diff | Optimal Operational Regime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Decision Tree (Tuned)** | Axis-Aligned Tree | $0.9198$ | $-0.0642$ | $-0.0269$ | **$-0.0030$** | **$-0.0145$** | **$-0.0002$** | $+0.0008$ | Unscaled features and deployment spikes. |
| **k-NN ($k=7$)** | Instance-Based | **$0.9326$** | $-0.0554$ | $-0.0214$ | **$-0.0002$** | $-0.1436$ | $-0.2121$ | $-0.0007$ | Clean normalized metric pipelines. |
| **Gaussian Naive Bayes** | Generative Bayes | $0.9071$ | **$-0.0216$** | **$-0.0152$** | $-0.0784$ | $-0.2012$ | $-0.1400$ | **$+0.0152$** | VIF-pruned features and MCAR data. |
| **Depth-4 Tree Rule Extraction** | Shallow Rule Tree | $0.8053$ | $-0.2367$ | $-0.0667$ | $-0.0549$ | $-0.0698$ | **$0.0000$** | $-0.0509$ | Fast transparent gating (zero `BARBUNYA` recall on Seed 42). |

*Note: On full-data clustering ($N = 13{,}543$), Hierarchical Ward ($k=7$) achieves $\text{ARI} = 0.6749$ (Silhouette $0.2886$), $k$-Means ($k=7$, `n_init=10`) achieves $\text{ARI} = 0.6669$ (Silhouette $0.3088$), and DBSCAN ($\varepsilon = 1.5$, $\text{min\_samples} = 10$) isolates $487$ pure `BOMBAY` grains with $1.71\%$ noise ($\text{ARI} = 0.0343$; $2$-cluster Silhouette $0.5702$ is not directly comparable to $7$-cluster partitions).*

---

## Five Key Findings

1. **The 100% BOMBAY Outlier Paradox:** All $522/522$ `BOMBAY` beans ($100.0\%$) fall above the global `Area` upper IQR fence ($99{,}031.25$ pixels), yet `BOMBAY` achieves $1.0000$ F1 across every classifier and isolates cleanly in DBSCAN Cluster 1 ($487$ pure grains).
2. **Unscaled Distance Collapse:** Raw ranges span $75.5\text{M}\times$ (`Area`/`ShapeFactor2`) and $78.2\text{M}\times$ (`ConvexArea`/`ShapeFactor2`). Unscaled Euclidean 10-NN shares just $0.0151$ Jaccard overlap with StandardScaler, dropping 10-NN purity by $0.2498$, $k$-NN Macro-F1 by $0.2121$, and $k$-Means ARI from $0.6672$ to $0.3797$ (despite an inflated $0.5347$ raw Silhouette from 1D size banding).
3. **Naive Bayes Gain Under Iterative VIF Pruning:** Sorting features on `train_df` by combined ANOVA/MI rank, pruning at $|r| < 0.90$, and iteratively removing high-VIF predictors until $\text{VIF} \le 10$ leaves $7$ features, cuts mean max VIF from $313{,}596.95$ to $6.21$, and raises Gaussian Naive Bayes Macro-F1 by $+0.0152$ ($0.9071 \to 0.9223$).
4. **Train-Only vs. Train+Test Outlier Asymmetry:** Decision Trees keep Macro-F1 drops small under both Train-Only ($0.0030$) and Train+Test ($0.0145$) $+8\sigma$ spikes, whereas $k$-NN survives Train-Only ($0.0002$) but drops $0.1436$ once test queries experience spikes, while $k$-Means ARI falls from $0.6672$ to $0.2534$.
5. **Full-Donor k-NN Imputation Advantage:** Using paired MCAR masks with full standardized training donors (and `is_train=True` self-exclusion in clustering), $k$-NN imputation beats Median imputation in all $10$ paired seeds across every missingness fraction, holding Decision Tree within the $0.02$ cutoff through $20\%$ MCAR and gaining $+0.0373 \pm 0.0067$ F1 ($+0.0877 \pm 0.0055$ $k$-Means ARI) at $30\%$ MCAR.

---

## Dataset Attribution and Provenance

* **UCI Repository DOI:** [10.24432/C50S4B](https://doi.org/10.24432/C50S4B)
* **Primary Publication:** Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507. [https://doi.org/10.1016/j.compag.2020.105507](https://doi.org/10.1016/j.compag.2020.105507)
* **Dataset Mirror (Google Drive):** [Direct Download Link](https://docs.google.com/spreadsheets/d/1AEydjVjItMCaLwIYIttbSQa0ZHGTV4yA/edit?usp=sharing&ouid=111969229142560713820&rtpof=true&sd=true)

---

## Repository Architecture

```text
cse477-group10-stress-test/
├── data/
│   ├── original/
│   │   ├── Dry_Bean_Dataset.xlsx          # Original UCI raw Excel dataset
│   │   └── Dry_Bean_Dataset.txt           # Official metadata text file
│   └── cleaned/
│       └── dry_bean_cleaned.csv           # Deduplicated baseline (13,543 records)
├── notebooks/
│   └── project_analysis.ipynb             # Executable research notebook (Stages 1-13)
├── src/
│   ├── __init__.py
│   ├── analysis.py                        # Data loading, quality audit, and Stages 1-7
│   ├── stress_tests.py                    # Stages 8-13 and 10-seed stress tests
│   └── run_all.py                         # Full end-to-end CLI pipeline runner
├── results/
│   ├── figures/                           # 17 figure pairs (fig01..fig16 + fig09b, PNG + PDF)
│   └── tables/                            # CSV tables (including 10-seed & paired logs) + metrics_summary.json
├── report/
│   ├── project_report.pdf                 # Compiled final research report (PDF)
│   └── latex/
│       ├── main.tex                       # Overleaf-ready LaTeX research report
│       └── references.bib                 # 18 verified BibTeX references
├── presentation/
│   └── Surviving Imperfect Data Presentation.pptx  # Final 14-slide presentation deck
├── requirements.txt                       # Python dependencies
└── README.md                              # Project documentation
```

---

## Quickstart and Reproducibility

### 1. Local Python Environment

```bash
git clone https://github.com/zubayearBK/cse477-dry-bean-stress-test.git
cd cse477-dry-bean-stress-test

python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt

# Run complete 10-seed pipeline (Stages 1-13)
python -u src/run_all.py
```

### 2. Google Colab Execution

Open `notebooks/project_analysis.ipynb` in Google Colab via the badge above. Code Cell 1 and Code Cell 2 clone the repository and load the dataset automatically.

### 3. Overleaf LaTeX Compilation

1. Upload `report/latex/main.tex` and `report/latex/references.bib` to Overleaf.
2. Create a `figures/` directory in Overleaf and upload the 17 figures (`fig01` through `fig16` plus `fig09b`) from `results/figures/`.
3. Compile with **pdfLaTeX**.
