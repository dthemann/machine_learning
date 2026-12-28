# Companion notebooks of the interactive course

Twenty-three notebooks, one for each unit of the interactive course in [`../site`](../site) (see [`../README.md`](../README.md) for how to open it).

Every notebook contains the code cells shown in its unit, in the same order, with the output of a real run. The last cells draw plots that the course shows as live charts. The printed output of each notebook is compared automatically with the output shown in the course (`python tools/build_nb.py --check` in the folder above).

## How to run

1. Use Python 3.11 or newer. The notebooks were built with Python 3.13.
2. Install the libraries: `pip install -r requirements.txt`
3. Start Jupyter in this folder (`jupyter lab`), open a notebook and run the cells from top to bottom.

All data are in the `data` folder and nothing is downloaded at run time, with one exception: the last two code cells of notebook 20 read `data/sts.csv`, which is not stored in the repository. Create it once with `python ../tools/fetch_sts.py`. PyTorch is needed for units 19 and 20 only, and umap-learn for unit 17 only.

Most notebooks finish in under a minute on a laptop. Units 13 (tuning), 19 (neural networks) and 20 (fine-tuning) take a few minutes.

## The notebooks

| Unit | File | Topic | Data |
|---|---|---|---|
| 1 | `01_the_learning_problem_and_the_workflow.ipynb` | The learning problem and the workflow | Palmer penguins |
| 2 | `02_preparing_data_without_leaking.ipynb` | Preparing data without leaking | California housing · bank marketing |
| 3 | `03_linear_regression_and_regression_metrics.ipynb` | Linear regression and regression metrics | Diabetes progression |
| 4 | `04_regularisation_and_bias_variance.ipynb` | Regularisation and bias–variance | Bike sharing · diabetes |
| 5 | `05_logistic_regression_and_classification_metrics.ipynb` | Logistic regression and classification metrics | Breast-cancer diagnostics |
| 6 | `06_validation.ipynb` | Validation: how sure is the score? | ESOL solubility · bank marketing |
| 7 | `07_k_nearest_neighbours.ipynb` | k-nearest neighbours | Palmer penguins |
| 8 | `08_naive_bayes_and_discriminant_analysis.ipynb` | Naive Bayes and discriminant analysis | Palmer penguins · SMS spam |
| 9 | `09_support_vector_machines.ipynb` | Support vector machines | Breast-cancer diagnostics |
| 10 | `10_decision_trees.ipynb` | Decision trees | Palmer penguins · telco churn |
| 11 | `11_random_forests.ipynb` | Random forests | Palmer penguins · ESOL solubility |
| 12 | `12_gradient_boosting.ipynb` | Gradient boosting | Bike sharing · California housing |
| 13 | `13_hyperparameter_tuning_strategies.ipynb` | Hyperparameter tuning strategies | California housing |
| 14 | `14_imbalance_thresholds_and_calibration.ipynb` | Imbalance, thresholds and calibration | Bank marketing |
| 15 | `15_interpreting_models.ipynb` | Interpreting models | California housing · telco churn |
| 16 | `16_clustering_and_anomaly_detection.ipynb` | Clustering and anomaly detection | Palmer penguins · California housing · breast cancer |
| 17 | `17_dimensionality_reduction.ipynb` | Dimensionality reduction | Handwritten digits · breast cancer |
| 18 | `18_time_series_forecasting.ipynb` | Time-series forecasting | Bike sharing · airline passengers |
| 19 | `19_neural_networks.ipynb` | Neural networks: training and tuning | Handwritten digits · bike sharing |
| 20 | `20_fine_tuning_and_judging_generated_output.ipynb` | Fine-tuning and judging generated output | SMS spam · rated sentence pairs |
| 21 | `21_models_in_production.ipynb` | Models in production | Bank marketing, in date order |
| 22 | `22_fairness.ipynb` | Fairness | Loan applications (simulated) |
| 23 | `23_capstone.ipynb` | Capstone: a churn campaign from question to monitoring plan | Telco churn |

## Versions used for the stored output

Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, LightGBM 4.7.0, XGBoost 3.4.1, SHAP 0.54.1, Optuna 5.1.0, imbalanced-learn 0.14.2, umap-learn 0.6.0, statsmodels 0.15.0, PyTorch 2.15.0.

Other versions can change numbers in the last digits. Two cells depend on details of specific versions and say so in a comment: the partial-dependence check in unit 15 (scikit-learn 1.9.1) and the UMAP layout option in unit 17 (umap-learn 0.6).

## Data

The data files, their sources and their terms are listed in [`../README.md`](../README.md#data). Column names were shortened, the normalised weather columns of the bike data were converted back to °C, per cent and km/h, and the solubility values were rounded to four decimals. No rows were removed. `loan_applications.csv` is a simulated data set copied unchanged from the `data` folder in the root of this repository.
