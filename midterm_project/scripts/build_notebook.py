"""Generate the readable notebook from short cells; normally edit the notebook itself."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def markdown(text):
    cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(dedent(text).strip()))


markdown("""
# Online Shopping Purchase Prediction

**ML Zoomcamp midterm project.** Can recorded browsing and visitor information
distinguish shopping sessions that ended in a purchase?

An e-commerce analyst could use this prototype to explore historical purchase
patterns. The target is `Revenue` (purchase = 1). This is a classification exercise
using completed session summaries: it does not demonstrate early intervention,
causal effects, or increased sales.

Source: [UCI Online Shoppers Purchasing Intention](https://doi.org/10.24432/C5F88Q),
Sakar & Kastro (2018), CC BY 4.0. UCI describes 12,330 sessions and 17 predictors;
1,908 sessions ended in a purchase. See `data/README.md` for download and attribution.

Run `python download_data.py` first. Select this project's Python 3.12 environment.
Running all cells re-executes the same training logic as `python train.py` and
replaces the generated artifact and reports. Model selection uses no test results.
""")
code("""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown

from common import DATA_PATH, PROJECT_DIR, TARGET, FEATURES, NUMERIC_FEATURES, load_data, split_data
from train import candidate_models, run_training

pd.set_option('display.max_columns', 25)
pd.set_option('display.precision', 4)
""")
code("""
%matplotlib inline
plt.rcParams.update({'figure.figsize': (8, 4), 'axes.spines.top': False, 'axes.spines.right': False})
""")
markdown("""
## 1. Inspect and clean the data

UCI describes separate users over one year. We still remove duplicate predictor
rows **before splitting** so identical examples cannot cross split boundaries.
The shared loader raises an error if identical predictors have conflicting labels.

We exclude `PageValues` from every model. UCI defines it using page value before
an e-commerce transaction; the dataset does not establish its independent
availability at the intended prediction time. This is a conservative design
decision, not proof that the column always leaks the label. `Revenue` is only a target.
""")
code("""
raw = pd.read_csv(DATA_PATH)
df = load_data()
print('Raw rows and columns:', raw.shape)
print('Duplicate predictor rows removed:', len(raw) - len(df))
print('Remaining sessions:', len(df))
print('Model features:', len(FEATURES))
display(raw.dtypes.to_frame('dtype'))
""")
markdown("""
## 2. Split before exploratory analysis

Use a fixed stratified 60% training / 20% validation / 20% test split. All plots
and relationships below use **training data**. Validation selects the model family
and threshold; the test set is reserved for the final report.

Operating system, browser, region and traffic type are category codes. One-hot
encoding represents them as categories without implying numeric order. All seven
categorical features are converted to strings consistently in training and serving.
""")
code("""
X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
eda = df.loc[X_train.index].copy()
print('Train / validation / test rows:', len(X_train), len(X_val), len(X_test))
display(eda[FEATURES + [TARGET]].head())
""")
code("""
missing = eda[FEATURES + [TARGET]].isna().sum().sort_values(ascending=False)
display(missing.to_frame('missing_training_values'))
display(eda[NUMERIC_FEATURES].describe().T)
""")
markdown("""
## 3. Explore the purchase target

Purchases are the minority. A classifier that always says 'no purchase' can have
high accuracy while detecting no purchasers. We use **average precision (AP)** as
the primary ranking metric and ROC AUC as a secondary metric. AP summarizes the
precision-recall tradeoff; it is not the trapezoidal area under the PR curve.
We also report precision, recall, F1 and a confusion matrix at a chosen threshold.
""")
code("""
target_counts = y_train.value_counts().sort_index()
display(target_counts.rename(index={0: 'No purchase', 1: 'Purchase'}).to_frame('sessions'))
print(f'Training purchase rate: {y_train.mean():.2%}')
print(f'Always-no-purchase accuracy: {1 - y_train.mean():.2%}')
target_counts.rename(index={0: 'No purchase', 1: 'Purchase'}).plot.bar(color=['#587c99', '#e59846'], rot=0)
plt.title('Training target distribution')
plt.ylabel('Sessions')
plt.tight_layout()
plt.show()
""")
markdown("""
## 4. Missing values, ranges, and unusual values

The original data has no reported missing values; we verify it above. Pipelines
still impute median numeric values and the most frequent categories **inside each
training fold**. The API requires complete valid records.

Page counts and durations can be heavily skewed. Inspect both their distributions
and upper quantiles. We retain valid large sessions; no data-dependent clipping
threshold is chosen using validation or test data.
""")
code("""
selected_numeric = ['Administrative', 'ProductRelated', 'ProductRelated_Duration', 'BounceRates', 'ExitRates', 'SpecialDay']
eda[selected_numeric].hist(bins=35, figsize=(12, 8), color='#587c99')
plt.suptitle('Training numeric distributions')
plt.tight_layout()
plt.show()
""")
code("""
display(eda[NUMERIC_FEATURES].quantile([0, 0.5, 0.95, 0.99, 1]).T)
duration_summary = eda.groupby(TARGET)['ProductRelated_Duration'].agg(['count', 'median', 'mean'])
display(duration_summary.rename(index={0: 'No purchase', 1: 'Purchase'}))
""")
markdown("""
## 5. Compare categories and purchase rates

Counts matter alongside rates: small groups have unstable estimates. These are
descriptive associations, not evidence that a visitor type or campaign causes
purchases. The category-code plots deliberately treat codes as labels.
""")
code("""
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for column, ax in zip(['Month', 'VisitorType', 'TrafficType', 'Weekend'], axes.flat):
    summary = eda.groupby(column)[TARGET].agg(['count', 'mean'])
    summary['mean'].plot.bar(ax=ax, color='#587c99', rot=45)
    ax.set_title(f'Purchase rate by {column} (training)')
    ax.set_ylabel('Purchase fraction')
plt.tight_layout()
plt.show()
""")
code("""
for column in ['VisitorType', 'Month', 'TrafficType', 'Weekend']:
    print(column)
    display(eda.groupby(column)[TARGET].agg(sessions='size', purchase_rate='mean').sort_values('purchase_rate', ascending=False))
""")
markdown("""
## 6. Numeric associations and feature importance

Spearman correlation helps inspect monotonic relationships in skewed variables.
Correlated variables can share predictive information. Later we use validation
permutation importance to measure the change in AP when one input is shuffled.
Neither method provides a causal explanation.
""")
code("""
correlations = eda[NUMERIC_FEATURES + [TARGET]].corr(method='spearman')
display(correlations[TARGET].drop(TARGET).sort_values().to_frame('spearman_with_purchase'))
fig, ax = plt.subplots(figsize=(9, 7))
heatmap = ax.imshow(correlations, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(correlations)), correlations.columns, rotation=90)
ax.set_yticks(range(len(correlations)), correlations.index)
fig.colorbar(heatmap, ax=ax, label='Spearman correlation')
plt.title('Training numeric correlations')
plt.tight_layout()
plt.show()
""")
markdown("""
## 7. Train a baseline and tune three models

We compare a `DummyClassifier(strategy='prior')` baseline, logistic regression,
a decision tree and a random forest. Logistic regression scales numeric features;
trees use unscaled numeric features. Both use the same category encoding.

The explicit grids below are defined in `train.py`. `GridSearchCV` uses **three
stratified folds within training data only**, refitting preprocessing in every fold.
It selects hyperparameters by AP. The best member of each model family is then
compared by validation AP. Class weights are a modeling choice; the selected
probabilities have not been calibrated for business use.
""")
code("""
for name, (estimator, scale_numeric, parameters) in candidate_models().items():
    print(name, '| scale numeric:', scale_numeric)
    print(parameters)
""")
code("""
# This is the exact implementation used by the command-line training script.
# It saves the fitted preprocessing together with the selected model.
metrics = run_training()
reports = PROJECT_DIR / 'reports'
comparison = pd.read_csv(reports / 'model_comparison.csv')
display(comparison)
""")
code("""
tuning = pd.read_csv(reports / 'tuning_results.csv')
best_per_family = tuning.sort_values('mean_average_precision', ascending=False).groupby('model', sort=False).head(3)
display(best_per_family)
""")
markdown("""
## 8. Choose a threshold on validation data

After choosing the model family by validation AP, choose the probability threshold
with the highest validation F1. Prefer the higher threshold in an exact tie.
This balances precision and recall for the exercise; a real deployment requires
business costs or a contact budget. The same validation set serves two choices,
so its reported scores can be optimistic. The untouched test set estimates the
performance of the full frozen choice.

We **keep the model fitted on the training partition**. Refitting on validation
would change the probability scale used to choose the threshold. This trades some
training data for an evaluation and API artifact that match exactly.
""")
code("""
thresholds = pd.read_csv(reports / 'thresholds.csv')
display(thresholds.loc[thresholds.selected])
thresholds.plot(x='threshold', y=['precision', 'recall', 'f1'], figsize=(9, 4))
plt.axvline(metrics['selection']['threshold'], color='gray', linestyle='--')
plt.title('Threshold tradeoff: validation set')
plt.ylabel('Score')
plt.tight_layout()
plt.show()
""")
code("""
importance = pd.read_csv(reports / 'feature_importance.csv')
display(importance)
display(Image(filename=str(reports / 'feature_importance.png')))
""")
markdown("""
## 9. Final held-out evaluation

The training function freezes the chosen model and threshold before predicting
the test partition. No test score participates in hyperparameter selection, model
selection, threshold selection or feature importance. Re-running this notebook is
a reproducibility check, not a reason to adjust parameters after seeing the test.
""")
code("""
display(pd.DataFrame({'selected_model': metrics['test'], 'dummy_prior': metrics['test_baseline']}).drop(index='confusion_matrix'))
print('Selected model:', metrics['selection']['model_name'])
print('Best parameters:', metrics['models'][metrics['selection']['model_name']]['best_params'])
display(Image(filename=str(reports / 'precision_recall_curve.png')))
display(Image(filename=str(reports / 'roc_curve.png')))
display(Image(filename=str(reports / 'confusion_matrix.png')))
""")
code("""
test = metrics['test']
baseline = metrics['test_baseline']
display(Markdown(
    f"The selected **{metrics['selection']['model_name']}** achieves test AP **{test['average_precision']:.3f}** "
    f"versus the prior baseline **{baseline['average_precision']:.3f}**, and ROC AUC **{test['roc_auc']:.3f}**. "
    f"At threshold **{test['threshold']:.3f}**, precision is **{test['precision']:.1%}** and recall is **{test['recall']:.1%}**. "
    f"This is evidence of useful ranking on this dataset, with substantial false positives; it is not a guarantee of business value."
))
print('Most influential validation features:', ', '.join(importance.head(5).feature))
""")
markdown("""
## 10. Reproduce and serve

The notebook and scripts share `common.py` and `train.py`. The saved artifact
contains the encoder, imputation, scaling (where used), classifier, threshold,
features, dataset checksum, parameters and package versions.

From this folder, with the environment active:

```bash
python train.py
python -m unittest discover -s tests -v
python serve.py
```

In a second terminal: `python test_request.py`. The service has `GET /health`
and `POST /predict`. See `examples/session.json`, the input schema, Docker commands,
and submission steps in [README.md](README.md).

## Limitations and next steps

- Session totals restrict the demonstrated prediction time. Excluding `PageValues`
  does not establish that all remaining aggregate analytics are available early.
- These older observations cover one site/year. A random stratified split cannot
  demonstrate performance on future traffic; exact dates are absent. A later
  dataset should support time-based evaluation and drift checks.
- Class weights and F1 threshold selection do not establish calibrated purchase
  probabilities or campaign profitability. False positives remain substantial.
- Rare categories have limited evidence. The API accepts unseen positive category
  codes with `handle_unknown='ignore'`; monitor them in any later deployment.
- This is an educational historical prototype. Cloud deployment is optional and
  has not been performed. Docker execution must be verified on a Docker-enabled host.
""")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    "kernelspec": {"display_name": "Python 3 (midterm_project)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
nbf.validate(notebook)
nbf.write(notebook, ROOT / "notebook.ipynb")
print(f"Created {len(cells)} notebook cells.")
