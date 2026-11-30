"""Customer churn prediction (binary classification).

The dataset has no churn column, so the target is derived from purchase
behaviour: features up to a cutoff date, label from the following 90 days.

Modules
-------
config        cutoff, label window, feature lists, training settings
dataset       builds the labelled table and its summary
preprocessing ColumnTransformer + stratified split, fitted inside a pipeline
evaluate      metrics, cross-validation and the model-selection rule
plots         label check, ROC, confusion matrices, metric comparison
train         end-to-end CLI: train both models, compare, save, report
report        renders outputs/reports/churn_model_report.md
predict       ChurnPredictor: reusable inference on the saved pipeline
"""

from src.churn.dataset import ChurnDataset, load_churn_dataset

__all__ = ["ChurnDataset", "load_churn_dataset"]
