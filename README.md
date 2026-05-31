# CE634: Data Mining and Data Warehousing Case Study
## Topic: Loan Prediction using Data Mining Techniques

This repository contains the dataset, implementation script, notebook generator, and the final case study report for the **Loan Prediction using Data Mining Techniques** project, completed as part of the CE634 Data Mining and Data Warehousing course.

---

## 📁 Repository Structure

```
DATA MINING PROJECT/
│
├── Data_Mining_Case_Study.py       # Raw Python source code containing implementation steps
├── runnotebook.py                  # Notebook generator script: converts the Python script to .ipynb
├── Loan_Prediction.ipynb           # Generated Jupyter Notebook (Google Colab ready)
├── DM DW PROJECT REPORT.docx       # Final case study project report
├── train.csv                       # Training dataset (614 rows x 13 columns)
├── test.csv                        # Testing dataset (367 rows x 12 columns)
├── README.md                       # Project documentation (this file)
└── .gitignore                      # Git ignore rules
```

---

## 🛠️ Data Mining Tasks Implemented

### 1. Data Preprocessing & Cleaning
- Loaded and previewed the Kaggle Loan Prediction dataset (`train.csv`, `test.csv`).
- Handled missing values: Mode imputation for categorical columns, Median for continuous columns.
- Removed uninformative features (`Loan_ID`).
- Encoded all categorical variables using `LabelEncoder`.

### 2. Measures of Similarity & Dissimilarity
- **Cosine Similarity** — Measures directional alignment of applicant income/loan vectors.
- **Pearson Correlation** — Linear relationship between features.
- **Euclidean Distance** — Absolute spatial differences between applicant profiles.
- **Manhattan Distance** — Grid-path absolute differences.

### 3. Classification & Prediction
- **Decision Tree Classifier** — Accuracy: **77.24%**, root split on `Credit_History`.
- **Gaussian Naive Bayes Classifier** — Accuracy: **78.86%**, smooth probabilistic boundaries.

### 4. Clustering & Outlier Analysis
- **K-Means Clustering** — Segmented applicants into 3 financial tiers (Low / Medium / High).
- **Outlier Detection** — Boxplots flagging extreme income and loan size anomalies.

### 5. Visualizations
- Correlation Heatmap.
- Applicant Income Histogram.
- K-Means Cluster Scatter Plot (Applicant Income vs Loan Amount).
- Boxplots for Outlier Detection.

---

## 🚀 How to Run

### 1. Rebuild the Jupyter Notebook
If you make changes to the base script `Data_Mining_Case_Study.py`, you can regenerate the Jupyter Notebook by running:
```bash
python runnotebook.py
```
This generates `Loan_Prediction.ipynb` with properly segmented Markdown documentation and Code cells, ready to be uploaded and run in Google Colab.

### 2. Run on Google Colab
1. Go to [Google Colab](https://colab.research.google.com).
2. Click **File -> Upload notebook** and select `Loan_Prediction.ipynb`.
3. Run the first cell to upload `train.csv` and `test.csv` directly into the Colab environment.
4. Execute the remaining cells to run the models and output visualizations.

### 3. Run Locally
Alternatively, ensure the required Python packages are installed:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```
And open the notebook locally using Jupyter Notebook or JupyterLab.

---

## 📊 Results Summary

| Model | Accuracy |
| :--- | :--- |
| Decision Tree Classifier | 77.24% |
| Gaussian Naive Bayes Classifier | **78.86%** |

---

## 📚 Tools & Libraries
- **Python 3.x**
- **Pandas** — Data manipulation
- **NumPy** — Numerical operations
- **Scikit-Learn** — ML models, preprocessing, distance metrics
- **Matplotlib / Seaborn** — Visualization
