# Satellite Land Cover Classification

CPU-only classical machine learning study of spatial-spectral features in Landsat multispectral imagery.

## Research question
Does including the eight surrounding pixels improve land cover classification compared with the central pixel's four spectral measurements?

## Dataset
[UCI Statlog (Landsat Satellite)](https://doi.org/10.24432/C55887), Ashwin Srinivasan (1993), CC BY 4.0. The official split contains 4,435 training records and 2,000 test records. Each record has a 3 × 3 × 4 patch; central pixel features are columns 17–20 (one-based).

| Label | Class |
|---|---|
| 1 | Red soil |
| 2 | Cotton crop |
| 3 | Grey soil |
| 4 | Damp grey soil |
| 5 | Soil with vegetation stubble |
| 7 | Very damp grey soil |

Class 6 is not observed. Values are digital spectral measurements, not calibrated reflectance. The dataset does not provide coordinates or a reconstructable scene.

## Methods
- Training-only EDA: class distribution, feature histograms, correlation and descriptive statistics.
- Two fixed feature sets: central (4) and neighborhood (36).
- Majority-class dummy baseline, logistic regression, KNN, decision tree, random forest and RBF SVM.
- Standardization within each cross-validation fold for distance-based and linear models.
- Five-fold stratified cross-validation, seed 42; grid search optimizes macro F1. Default-model CV scores are also reported.
- Official test split is used only after all hyperparameters are selected. The champion of each representation is selected by training CV, not test performance.
- Report held-out accuracy, macro F1, balanced accuracy, class-level metrics, confusion matrices and per-model feature-ablation deltas.

## Reproduce on CPU
Requires Python 3.11 recommended. From repository root:
```sh
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.data
python -m src.eda
python -m src.benchmark --jobs 2
```
A network connection is needed to retrieve the original UCI archive. No GPU or deep learning framework is required.

## Repository
- src/data.py — data retrieval and validation.
- src/eda.py — training data analysis.
- src/benchmark.py — preprocessing, cross-validation, tuning and held-out evaluation.
- tests/ — data validation and synthetic end-to-end smoke tests.
- .github/workflows/benchmark.yml — CPU experiment in GitHub Actions.

## Outputs
The workflow is configured to upload a landsat-reports artifact on successful execution. Outputs include summary.json, feature_statistics.csv, class_distribution.png, central_band_histograms.png, correlation.png, benchmark.csv, selected_by_cv.csv, predictions.csv, feature_ablation.csv and PNG, per-champion classification reports and confusion matrices, and environment.txt. Open the repository Actions tab to inspect runs and download artifacts. Synthetic tests are not evidence of real-data accuracy.

## Results status
Implementation and experiment protocol are available. Real-data execution and results have not yet been verified. No accuracy or improvement is claimed until the experiment has successfully run.

## Limitations
Neighboring patches may overlap across the provided split; absence of coordinates prevents spatially independent validation and may inflate apparent generalization. This is a small historical single-scene benchmark, not an operational land cover map. Feature ablation compares representations but does not prove causal benefit or transfer to other sensors or regions. Grid-search CV scores may be optimistic; held-out test values must not guide subsequent tuning.

## Attribution
Dataset: Srinivasan, A. (1993). Statlog (Landsat Satellite). UCI Machine Learning Repository. https://doi.org/10.24432/C55887. CC BY 4.0.
Project development is AI-assisted. Source code and experimental results should be reviewed before research use.
