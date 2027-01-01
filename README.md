# User Verification Based on Mouse Dynamics

A Machine Learning course project for behavioral biometric user verification using cursor movement dynamics. By modeling kinematic and trajectory features from mouse actions across 28 users, the pipeline identifies registered users and rejects low-confidence outsider or bot activity via probability thresholding.

**Tech Stack:** Python · scikit-learn · LightGBM · pandas · NumPy · Matplotlib · Seaborn · Google Colab / Jupyter

![Architecture Overview](docs/architecture.png)

## Highlights

- **Behavioral Feature Set:** Uses 93,100 mouse action records across 28 users (`mdata.csv`, derived from the Balabit, Chao Shen, and DFL Mouse Dynamics datasets) with 39 attributes covering velocity (`v`, `vx`, `vy`), acceleration, angular velocity (`omega`), jerk, curvature, traveled distance, efficiency, deviation, sum of angles, 8-sector direction, elapsed time, and action type (MM / CC / DD).
- **Preprocessing & Feature Pruning:** Shuffles sequential session records, checks for nulls, standardizes features via `StandardScaler`, ranks feature importance with an entropy-based Decision Tree, and drops 3 near-zero-importance features (`minvx`, `minvy`, `max_curvature`) to retain 36 features on a 70/30 train/test split (`65,170` / `27,930`).
- **Exploratory Analysis:** Includes user/action-type distributions, correlation heatmaps, per-class ROC curves, normalized confusion matrices, and t-SNE 2D separability visualizations (see [`Project_report.pdf`](Project_report.pdf)).
- **Confidence-Thresholded Classification:** Compares Decision Tree, Random Forest, AdaBoost (with `GridSearchCV`), MLP, GBDT, LightGBM, and SVM; applying a prediction probability threshold (`P >= 0.7` on AdaBoost) filters uncertain predictions and raises test F1 from **0.77** to **0.89**.

## Model Comparison

Results reported in [`Project_report.pdf`](Project_report.pdf) on the 70/30 train/test split:

| Model | Train Precision | Train Accuracy | Train F1 | Test Precision | Test Accuracy | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AdaBoost (threshold = 0.7)** | 0.98 | 0.99 | 0.99 | **0.89** | **0.89** | **0.89** |
| Random Forest (threshold = 0.2) | 0.98 | 0.99 | 0.99 | 0.88 | 0.88 | 0.88 |
| AdaBoost | 0.76 | 0.77 | 0.77 | 0.77 | 0.77 | 0.77 |
| Random Forest | 0.99 | 0.99 | 0.98 | 0.76 | 0.77 | 0.77 |
| Decision Tree | 0.99 | 0.99 | 0.99 | 0.72 | 0.71 | 0.72 |
| MLP | 0.85 | 0.86 | 0.86 | 0.64 | 0.64 | 0.64 |
| LightGBM | 0.79 | 0.79 | 0.78 | 0.62 | 0.61 | 0.61 |
| GBDT | 0.49 | 0.48 | 0.49 | 0.43 | 0.42 | 0.41 |

## Repository Structure

```text
.
├── code/
│   ├── ML_project.ipynb      # EDA, feature selection, classifiers, thresholding & grid search
│   └── ML_project2.ipynb     # Gradient Boosting (GBDT) evaluation
├── docs/
│   └── architecture.png      # End-to-end ML pipeline diagram
├── Project_report.pdf        # Full project report, feature descriptions & t-SNE analysis
├── Project_ppt.pdf           # Course project presentation slides
├── respaper1.pdf             # Literature survey reference paper 1
├── respaper2.pdf             # Literature survey reference paper 2
└── README.md
```

## Getting Started

Both notebooks in `code/` were authored for **Google Colab** and load a local feature dataset named `mdata.csv` (not bundled in this repository; see [`Project_report.pdf`](Project_report.pdf) for the Balabit, Chao Shen, and DFL source datasets).

### Run in Google Colab
1. Upload [`code/ML_project.ipynb`](code/ML_project.ipynb) (main pipeline) or [`code/ML_project2.ipynb`](code/ML_project2.ipynb) (GBDT) to Google Colab.
2. Execute the first cell and upload `mdata.csv` when prompted by `google.colab.files.upload()`.
3. Run the remaining cells to reproduce preprocessing, model training, probability thresholding, and classification reports.

### Run Locally in Jupyter
```bash
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn jupyter
jupyter notebook code/ML_project.ipynb
```
> When running locally, replace the `google.colab` upload cell with `df = pd.read_csv("mdata.csv")`.

## Contributors

Machine Learning Course Project by **Aaditya Gupta**, **Harjeet Singh Yadav**, **Rohan Kulkarni**, and **Hemang Dahiya**.
