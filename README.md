<div align="center">

# ❄️ Winter ML Training

**A hands-on Machine Learning learning log and notebook collection covering the end-to-end ML workflow — from data ingestion, preprocessing, and EDA to regression, classification, and model evaluation.**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Arrays-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)

<p>
  <a href="#-about-this-repository">About</a> •
  <a href="#-ml-workflow-covered">Workflow</a> •
  <a href="#-notebooks-overview">Notebooks</a> •
  <a href="#-datasets-catalog">Datasets</a> •
  <a href="#-repository-structure">Structure</a> •
  <a href="#-getting-started">Getting Started</a> •
  <a href="#-roadmap">Roadmap</a>
</p>

</div>

---

## 📌 About This Repository

`winter-ml-training` documents a structured **Machine Learning training program** built with Python and Jupyter Notebooks (many originally authored in Google Colab). Each notebook isolates a core stage of the ML pipeline with:

- ✅ **Clear conceptual notes** explaining *why* a technique matters — not just *how* to call it
- ⚖️ **Trade-off comparisons** (e.g., `StandardScaler` vs. `MinMaxScaler`, imputation vs. dropping rows, `LabelEncoder` vs. `OneHotEncoder`)
- 🧪 **Reproducible experiments** using real-world and classic benchmark datasets
- 🛡️ **Best practices** highlighted throughout, including preventing data leakage during preprocessing

---

## 🔄 ML Workflow Covered

```mermaid
flowchart LR
    A["1. Dataset Input<br/>sklearn · CSV · Kaggle"] --> B["2. Exploratory<br/>Data Analysis (EDA)"]
    B --> C["3. Data Cleaning<br/>Missing & Duplicates"]
    C --> D["4. Feature Encoding<br/>Label & One-Hot"]
    D --> E["5. Feature Scaling<br/>Standard & MinMax"]
    E --> F["6. Train / Test Split<br/>Partition Data"]
    F --> G["7. Regression<br/>Linear · Poly · SVR · Trees"]
    F --> H["8. Classification<br/>Logistic Reg · KNN"]
    G --> I["9. Evaluation Metrics<br/>MAE · MSE · RMSE · R²<br/>Accuracy · CM · ROC/AUC"]
    H --> I

    style A fill:#1e3a5f,stroke:#4da6ff,color:#fff
    style B fill:#1e3a5f,stroke:#4da6ff,color:#fff
    style C fill:#1e3a5f,stroke:#4da6ff,color:#fff
    style D fill:#1e3a5f,stroke:#4da6ff,color:#fff
    style E fill:#1e3a5f,stroke:#4da6ff,color:#fff
    style F fill:#1e3a5f,stroke:#4da6ff,color:#fff
    style G fill:#1e3a5f,stroke:#4da6ff,color:#fff
    style H fill:#1e3a5f,stroke:#4da6ff,color:#fff
    style I fill:#14532d,stroke:#4ade80,color:#fff
```

---

## 📓 Notebooks Overview

### 🛠️ Preprocessing ([`Preprocessing/`](./Preprocessing))

| # | Notebook | Dataset Used | Key Concepts & APIs |
|:-:|:---------|:-------------|:--------------------|
| 1 | **[Dataset_Input.ipynb](./Preprocessing/Dataset_Input.ipynb)** | Iris (`sklearn` & Kaggle), `data.csv` | Loading data via `sklearn.datasets.load_iris()`, `pd.read_csv()`, and `kagglehub.dataset_download()` |
| 2 | **[Missing_And_Duplicates.ipynb](./Preprocessing/Missing_And_Duplicates.ipynb)** | `Placement_Dataset.csv` | Mean imputation (`fillna()` + `SimpleImputer` reference), dropping nulls (`dropna()`), duplicate detection/removal (`duplicated()`, `drop_duplicates()`), and data-loss analysis |
| 3 | **[Label_Encoding.ipynb](./Preprocessing/Label_Encoding.ipynb)** | `iris_data.csv` | Categorical encoding with `LabelEncoder` and `OneHotEncoder(sparse_output=False)` (plus `pd.get_dummies()` reference) and ordinal vs. nominal trade-offs |
| 4 | **[Data_Standardization.ipynb](./Preprocessing/Data_Standardization.ipynb)** | Sample 2D NumPy arrays | `StandardScaler` vs. `MinMaxScaler`, and preventing data leakage with `fit_transform()` (train) vs. `transform()` (test) |
| 5 | **[Train_Test_Split.ipynb](./Preprocessing/Train_Test_Split.ipynb)** | Breast Cancer (`sklearn.datasets`) | Loading 30-feature binary classification data, separating features (`X`) and target (`Y`), and 80/20 splitting with `train_test_split(..., test_size=0.2, random_state=2)` |

### 📈 Evaluation & Analysis ([`Evaluation_And_Analysis/`](./Evaluation_And_Analysis))

| # | Notebook | Dataset Used | Key Concepts & APIs |
|:-:|:---------|:-------------|:--------------------|
| 6 | **[Exploratory_Data_Analysis.ipynb](./Evaluation_And_Analysis/Exploratory_Data_Analysis.ipynb)** | Diabetes (`sklearn.datasets`) | DataFrame creation, `head`/`tail`, `shape`, `size`, `info`, `describe`, null & duplicate checks, `df.corr()`, Seaborn heatmap, Matplotlib scatter plot, and splitting `X` / `Y` |
| 7 | **[Evaluation_Metrics.ipynb](./Evaluation_And_Analysis/Evaluation_Metrics.ipynb)** | Diabetes (`sklearn.datasets`) | Fitting `LinearRegression` (80/20 split), computing **MAE**, **MSE**, **RMSE**, and **R² Score**, summary table, Actual vs. Predicted scatter plot, and residual distribution (`sns.histplot` with KDE) |

### 📉 Regression ([`Regression/`](./Regression))

| # | Notebook | Dataset Used | Key Concepts & APIs |
|:-:|:---------|:-------------|:--------------------|
| 8 | **[Single_Linear_Regression.ipynb](./Regression/Single_Linear_Regression.ipynb)** | `Salary_DataSet.csv` | Simple linear regression (`Y = b₀ + b₁X`), 80/20 split, training/test fit visualizations, and `r2_score` (train R² = `0.9412`) |
| 9 | **[Multiple_Linear_Regression.ipynb](./Regression/Multiple_Linear_Regression.ipynb)** | `M_Regression.csv` | Multiple linear regression (`Y = b₀ + b₁X₁ + … + bₙXₙ`), 70/30 split, predicting `Profit` from 3 spend features (test R² = `0.9355`) |
| 10 | **[Polynomial_Regression.ipynb](./Regression/Polynomial_Regression.ipynb)** | `Poly_dataSet.csv` | Non-linear curve fitting using `PolynomialFeatures(degree=2)` compared side-by-side against plain `LinearRegression` |
| 11 | **[Support_Vector_Regression.ipynb](./Regression/Support_Vector_Regression.ipynb)** | `Poly_dataSet.csv` | `SVR(kernel='rbf')` with mandatory `StandardScaler` on both `X` and `y`, plus `inverse_transform()` for predictions |
| 12 | **[DTR_And_RFR.ipynb](./Regression/DTR_And_RFR.ipynb)** | `Poly_dataSet.csv` | `DecisionTreeRegressor` (raw + `0.1`-step grid, level `8` prediction) vs. `RandomForestRegressor(n_estimators=10)` (`0.01`-step grid, level `6.5` prediction) |

#### 🏆 Non-Linear Model Comparison (`Poly_dataSet.csv`)

| Model | Notebook | Key Setting | Query Level | Predicted Salary |
|:------|:---------|:------------|:-----------:|-----------------:|
| **Linear Regression** *(baseline)* | `Polynomial_Regression.ipynb` | Degree `1` straight line | `6.5` | `330,378.79` |
| **Polynomial Regression** | `Polynomial_Regression.ipynb` | `PolynomialFeatures(degree=2)` | `6.5` | `189,498.11` |
| **Support Vector Regression (SVR)** | `Support_Vector_Regression.ipynb` | `kernel='rbf'` + `StandardScaler` | `6.5` | `170,370.02` |
| **Random Forest Regression** | `DTR_And_RFR.ipynb` | `n_estimators=10, random_state=0` | `6.5` | `167,000.00` |
| **Decision Tree Regression** | `DTR_And_RFR.ipynb` | `random_state=0` | `8.0` | `300,000.00` |

### 🎯 Classification ([`Classification/`](./Classification))

| # | Notebook | Dataset Used | Key Concepts & APIs |
|:-:|:---------|:-------------|:--------------------|
| 13 | **[Logistic_Regression.ipynb](./Classification/Logistic_Regression.ipynb)** | `LR.csv` | `LogisticRegression(random_state=0)`, 75/25 split, `StandardScaler`, `confusion_matrix`, `accuracy_score` (`0.89`), and train/test decision boundary plots (`contourf`) |
| 14 | **[K_Nearest_Neighbors.ipynb](./Classification/K_Nearest_Neighbors.ipynb)** | `LR.csv` | `KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)`, `confusion_matrix`, `accuracy_score` (`0.93`), `classification_report`, `roc_curve`, `roc_auc_score` (`0.9237`), and decision boundaries |

#### 🥇 Classifier Comparison (`LR.csv` — 75/25 Split, `100` Test Samples)

| Classifier | Accuracy | Confusion Matrix (`[[TN, FP], [FN, TP]]`) | ROC-AUC |
|:-----------|:--------:|:-----------------------------------------:|:-------:|
| **Logistic Regression** | **`0.89`** | `[[65, 3], [8, 24]]` | — |
| **K-Nearest Neighbors (`K=5`)** | **`0.93`** | `[[64, 4], [3, 29]]` | **`0.9237`** |

### 💡 Highlights & Key Takeaways

<details>
<summary><b>1. Dataset Input — Choosing the Right Source</b></summary>

- **Scikit-learn built-in datasets:** Fast prototyping with clean toy datasets.
- **Pandas local CSV:** Best for structured tabular files on disk or remote URLs.
- **Kaggle API (`kagglehub`):** Programmatic access to community datasets and benchmarks without manual downloads.
</details>

<details>
<summary><b>2. Exploratory Data Analysis — Know Your Data First</b></summary>

- Maps descriptive feature names (`age`, `sex`, `bmi`, `bp`, etc.) and target (`chance`) into a Pandas DataFrame.
- Checks structure, descriptive statistics, missing values, and duplicates before any modeling.
- Visualizes feature relationships with a **Seaborn correlation heatmap** and a **Matplotlib scatter plot** (`bmi` vs. `chance`).
</details>

<details>
<summary><b>3. Missing Values & Duplicates — Preserve Signal Carefully</b></summary>

- On `Placement_Dataset.csv` (`215 × 15`), mean imputation preserves all rows (risking reduced variance), whereas `dropna()` shrinks the dataset to `148 × 15` (**~31% data loss**).
- Includes commented reference patterns for `sklearn.impute.SimpleImputer` and `df.duplicated()` / `df.drop_duplicates()`.
</details>

<details>
<summary><b>4. Feature Encoding — Ordinal vs. Nominal</b></summary>

- **`LabelEncoder`:** Compact integer mapping; best for *ordinal* categories, as integers can imply unintended ranking for nominal data.
- **`OneHotEncoder` / `pd.get_dummies()`:** Binary indicator columns for *nominal* data; avoids artificial ordering at the cost of higher dimensionality.
</details>

<details>
<summary><b>5. Feature Standardization — The Golden Rule</b></summary>

- **`StandardScaler`:** Centers features to **mean = 0, std = 1** (great for SVMs, linear models, and distributions close to Gaussian).
- **`MinMaxScaler`:** Rescales values strictly to **`[0, 1]`** (useful for neural networks, KNN, and image data).
- ⚠️ **Prevent Data Leakage:** Always call `.fit_transform()` on **training data** and `.transform()` only on **test data**.
</details>

<details>
<summary><b>6. Train / Test Split — Fair Evaluation</b></summary>

- Partitions the Breast Cancer dataset (30 numerical features, binary target) into an **80% training set** and **20% test set** with a fixed `random_state=2` for reproducibility before fitting downstream classifiers such as Logistic Regression.
</details>

<details>
<summary><b>7. Model Evaluation Metrics — Measuring Regression Performance</b></summary>

- Trains a `LinearRegression` model on the Diabetes dataset (`442 × 10`, split into `353` train / `89` test samples with `random_state=2`).
- Reports test-set performance in a clean summary table:
  - **MAE:** `45.21` (average absolute error)
  - **MSE:** `3094.46` (heavily penalizes larger errors)
  - **RMSE:** `55.63` (error in the same units as the target)
  - **R² Score:** `0.44` (proportion of variance explained)
- Plots **Actual vs. Predicted** values and the **Prediction Error distribution** with a KDE curve (`sns.histplot`).
</details>

<details>
<summary><b>8–9. Simple & Multiple Linear Regression</b></summary>

- **Simple (`Salary_DataSet.csv`):** Models `Salary` from years of experience with an 80/20 split (`random_state=0`), plots both training and test sets against the regression line, and achieves a training R² of **`0.9412`**.
- **Multiple (`M_Regression.csv`):** Models `Profit` from `indoor`, `outdoor`, and `domestic` features with a 70/30 split (`random_state=0`), achieving a test R² of **`0.9355`**.
</details>

<details>
<summary><b>10. Polynomial Regression — Capturing Curvature</b></summary>

- Transforms the single `Level` feature into quadratic features via `PolynomialFeatures(degree=2)` so a linear model can fit curved relationships on `Poly_dataSet.csv`.
- Shows why a straight line overshoots at level `6.5` (`330,378.79`) compared to the degree-2 curve (`189,498.11`).
</details>

<details>
<summary><b>11. Support Vector Regression (SVR) — Scaling Is Mandatory</b></summary>

- Uses `SVR(kernel='rbf')` to fit non-linear trends inside an epsilon margin.
- Applies `StandardScaler` separately to `X` and `y` before training, then calls `sc_y.inverse_transform()` to convert scaled predictions back to salary units (`170,370.02` at level `6.5`).
</details>

<details>
<summary><b>12. Decision Tree & Random Forest Regression</b></summary>

- Fits a `DecisionTreeRegressor(random_state=0)` (visualized on both raw points and a `0.1`-step grid, predicting `300,000` at level `8`) alongside a `RandomForestRegressor(n_estimators=10, random_state=0)` (visualized on a `0.01`-step grid, predicting `167,000` at level `6.5`).
- Highlights the characteristic step-function predictions produced by tree-based regressors.
</details>

<details>
<summary><b>13. Logistic Regression — Linear Decision Boundary</b></summary>

- Classifies customer purchases (`LR.csv`: `Age`, `Salary` → `Purchased`) using a 75/25 split (`random_state=0`) and `StandardScaler`.
- Evaluates with a confusion matrix (`[[65, 3], [8, 24]]`) and **89% accuracy**, and plots linear decision boundaries for both training and test sets using `ListedColormap` and `contourf`.
</details>

<details>
<summary><b>14. K-Nearest Neighbors (KNN) — Non-Linear Classification & ROC/AUC</b></summary>

- Uses `KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)` (Euclidean distance) on the same scaled `LR.csv` split.
- Improves test performance to **93% accuracy** (`[[64, 4], [3, 29]]`), adds a full `classification_report` (macro avg F1 `0.92`, weighted avg F1 `0.93`), plots the **ROC curve**, reports **ROC-AUC = `0.9237`**, and visualizes curved train/test decision regions.
</details>

---

## 📊 Datasets Catalog

All CSV files are organized inside the [`Datasets/`](./Datasets) directory:

| File | Rows | Columns | Key Columns / Target | Common ML Use Case |
|:-----|-----:|--------:|:---------------------|:-------------------|
| [`data.csv`](./Datasets/data.csv) | 569 | 32* | `id`, `diagnosis`, cell radius/texture/area/etc. | Binary Classification (Breast Cancer Wisconsin) |
| [`diabetes.csv`](./Datasets/diabetes.csv) | 768 | 9 | `Pregnancies`, `Glucose`, `BMI`, `Age` → `Outcome` | Binary Classification |
| [`LR.csv`](./Datasets/LR.csv) | 400 | 3 | `Age`, `Salary` → `Purchased` | Binary Classification (Logistic Regression & KNN) |
| [`Placement_Dataset.csv`](./Datasets/Placement_Dataset.csv) | 215 | 15 | Academic scores, `workex`, `status`, `salary` | Data Cleaning, Classification & Regression |
| [`iris_data.csv`](./Datasets/iris_data.csv) | 150 | 6 | Sepal/Petal dimensions → `Species` | Multi-class Classification & Encoding |
| [`M_Regression.csv`](./Datasets/M_Regression.csv) | 50 | 4 | `indoor`, `outdoor`, `domestic` → `Profit` | Multiple Linear Regression |
| [`Salary_DataSet.csv`](./Datasets/Salary_DataSet.csv) | 30 | 2 | `Experences` → `Salary` | Simple Linear Regression |
| [`Poly_dataSet.csv`](./Datasets/Poly_dataSet.csv) | 10 | 2 | `Level` → `Salary` | Polynomial Regression |
| [`DataSet.csv`](./Datasets/DataSet.csv) | 10 | 4 | `Developer`, `Age`, `Salary`, `Married` | Preprocessing & Missing-Value Practice |

<sub>* `data.csv` contains 32 named columns (plus a trailing empty delimiter in the CSV header).</sub>

---

## 🗂️ Repository Structure

```text
winter-ml-training/
├── 📁 Preprocessing/                    # Data ingestion, cleaning, encoding, scaling & splitting
│   ├── Dataset_Input.ipynb              # Loading data (sklearn, CSV, kagglehub)
│   ├── Missing_And_Duplicates.ipynb     # Imputation, dropping nulls & deduplication
│   ├── Label_Encoding.ipynb             # LabelEncoder & OneHotEncoder
│   ├── Data_Standardization.ipynb       # StandardScaler, MinMaxScaler & leakage rule
│   └── Train_Test_Split.ipynb           # 80/20 train/test split on Breast Cancer data
├── 📁 Evaluation_And_Analysis/          # EDA & model performance evaluation
│   ├── Exploratory_Data_Analysis.ipynb  # Stats, null checks, heatmaps & scatter plots
│   └── Evaluation_Metrics.ipynb         # LinearRegression + MAE, MSE, RMSE, R² & residual plots
├── 📁 Regression/                       # Supervised regression algorithms (5 notebooks)
│   ├── Single_Linear_Regression.ipynb   # Simple linear regression on Salary_DataSet.csv
│   ├── Multiple_Linear_Regression.ipynb # Multiple linear regression on M_Regression.csv
│   ├── Polynomial_Regression.ipynb      # Degree-2 polynomial vs. linear baseline
│   ├── Support_Vector_Regression.ipynb  # RBF SVR with StandardScaler & inverse_transform
│   └── DTR_And_RFR.ipynb                # Decision Tree & Random Forest regression
├── 📁 Classification/                   # Supervised classification algorithms (2 notebooks)
│   ├── Logistic_Regression.ipynb        # Logistic Regression on LR.csv (89% accuracy)
│   └── K_Nearest_Neighbors.ipynb        # KNN (K=5) + classification report & ROC/AUC (93%)
├── 📁 Datasets/                         # 9 bundled CSV datasets for practice
│   ├── data.csv
│   ├── DataSet.csv
│   ├── diabetes.csv
│   ├── iris_data.csv
│   ├── LR.csv
│   ├── M_Regression.csv
│   ├── Placement_Dataset.csv
│   ├── Poly_dataSet.csv
│   └── Salary_DataSet.csv
├── 📁 Libraries/                        # Planned: NumPy, Pandas, Matplotlib, Seaborn notes
└── 📄 README.md
```

---

## 🚀 Getting Started

### Option 1: Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/aryan6002261/winter-ml-training.git
   cd winter-ml-training
   ```

2. **Install the required Python packages:**
   ```bash
   pip install numpy pandas scikit-learn matplotlib seaborn kagglehub jupyter
   ```

3. **Launch Jupyter Notebook (or JupyterLab):**
   ```bash
   jupyter notebook
   ```

> **📝 Note on CSV paths:** Notebooks in `Preprocessing/`, `Regression/`, and `Classification/` reference CSVs by filename only (e.g., `pd.read_csv('Placement_Dataset.csv')` or `pd.read_csv('LR.csv')`), while local copies live in `Datasets/`. Either update the path to `'../Datasets/<filename>.csv'` or upload the CSV when running inside Google Colab.

### Option 2: Open in Google Colab

Click any `.ipynb` file on GitHub and replace `github.com` with `colab.research.google.com/github` in the URL (or upload the notebook directly to [Google Colab](https://colab.research.google.com/)). For the Kaggle snippet in `Preprocessing/Dataset_Input.ipynb`, ensure `kagglehub` is installed and accessible.

---

## 🧰 Tech Stack

| Category | Tools |
|:---------|:------|
| **Language** | Python 3 |
| **Environment** | Jupyter Notebook, Google Colab |
| **Data Manipulation** | NumPy, Pandas |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn (`datasets`, `preprocessing`, `impute`, `model_selection`, `linear_model`, `svm`, `tree`, `ensemble`, `neighbors`, `metrics`) |
| **Dataset Access** | `kagglehub` |

---

## 🗺️ Roadmap

- [x] Dataset ingestion (`sklearn`, local CSV, `kagglehub`)
- [x] Exploratory Data Analysis (summary stats, correlation heatmap, scatter plot)
- [x] Handling missing values & duplicate records
- [x] Categorical encoding (`LabelEncoder`, `OneHotEncoder`)
- [x] Feature standardization (`StandardScaler`, `MinMaxScaler`)
- [x] Train/test splitting (`train_test_split`)
- [x] Regression evaluation metrics (`MAE`, `MSE`, `RMSE`, `R²` + residual plots)
- [x] Supervised learning — **Regression** (`Regression/`: Simple, Multiple, Polynomial, SVR, Decision Tree & Random Forest)
- [x] Supervised learning — **Classification** (`Classification/`: Logistic Regression, K-Nearest Neighbors)
- [x] Classification evaluation metrics (accuracy, confusion matrix, precision/recall, F1, ROC curve & AUC)
- [ ] More classification algorithms (`SVM`, Naive Bayes, Decision Tree & Random Forest Classifiers)
- [ ] Dedicated library practice notebooks (`Libraries/`)

---

## 👤 Author

**Aryan Sharma** — [@aryan6002261](https://github.com/aryan6002261)

If you find these notes helpful for learning Machine Learning fundamentals, feel free to ⭐ **star the repository**!

<div align="center">
  <sub>Built during Winter ML Training • Powered by Python & Scikit-learn</sub>
</div>
