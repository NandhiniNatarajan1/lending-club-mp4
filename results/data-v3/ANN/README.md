# ANN results on data-v3

ANN-only results from the data-v3 run of the mini-project 3 analysis (`lending_club_teammate_data_v3.ipynb`, team repository commit `0c497ce`, `data/loans_clean.parquet` with SHA-256 `e6c298ba…c97c2`). No other model family's numbers are in this folder.

- **Data.** Training loans: 159,554 issued Sep 2012 – Dec 2013 (4.32% bad). Test loans: 200,268 issued Jan – Oct 2014 (4.64% bad). A loan counts as bad if it went bad within 12 months of issue.
- **Inputs.** The team's `model_a()` and `no_bureau()` feature lists, passed through `Preprocessor(scale=True)` fitted on the training loans. With all features this gives 174 model inputs.
- **Final ANN.** scikit-learn's `MLPClassifier`, trained one epoch at a time by `MLPStopOnLogLoss` (code in `notebooks/lending_club_final_ann.ipynb`).
  - Hyper-parameters: layers (64, 32), α 0.0857, learning rate 0.0003, batch 256.
  - Stopping: it stops once the log-loss on a stratified 10% of the training loans has not improved for 10 epochs, and keeps the best epoch's weights.
- **scikit-learn's rule.** `MLPClassifier(early_stopping=True)` watches validation *accuracy* instead. It was tuned by its own search: layers (32), α 0.0013, learning rate 0.003, batch 256. It is superseded and is kept here only for comparison.

## result_data/

| File | Contents |
|:---|:---|
| `ann_test_metrics.csv` | Final ANN, seed 42, on the nine feature sets: AUC, Gini, KS, PR-AUC, Brier, Brier skill, log loss, epoch kept and epochs run, fit seconds. Brier skill = 1 − Brier / 0.04423, where 0.04423 is the Brier score of predicting the test bad rate for every loan. |
| `ann_cross_validation.csv` | Cross-validated AUC on the training loans. Each rule has its own random search (12 candidates, 3 stratified folds, all features), shown with the hyper-parameters it chose. A third row gives the final ANN's out-of-fold AUC without FICO and the LC grade. |
| `ann_seed_check_runs.csv` | Every seed-check fit: 2 rules × 9 feature sets × seeds 42 and 1–5 (108 rows), each with its test AUC, epoch kept and epochs run. |
| `ann_seed_check_summary.csv` | The seed check by rule and feature set: seed 42 beside seeds 1–5 (min, max, mean, sd, median epoch kept), and the AUC spread over all six seeds. |
| `ann_auc_differences_delong.csv` | Test AUC lost when a feature group is removed: `delta_AUC` = AUC of `set_a` − AUC of `set_b`; for a removal, `set_a` is the fuller set. Each row has its paired DeLong 95% interval and p-value, computed on the same test loans. |

## figures/

| File | Shows |
|:---|:---|
| `ann_roc_curves.png` | ROC curves on the test loans: the two stopping rules with all features, and the final ANN on the five main feature sets. |
| `ann_auc_ablation.png` | The DeLong table as a chart: AUC lost with 95% intervals. It leaves out the head-to-head "Non-score data vs. scores only", which is not a removal. |
| `ann_seed_check.png` | Test AUC over six seeds for both rules on all nine feature sets. |
| `ann_training_curves.png` | What each rule watches during training (all features, seed 42): validation accuracy, which sits at the accuracy of calling every loan good, against validation log-loss. |

## Notes

- Seed 42 is the fit in every table. Seeds 1–5 appear only in the seed check.
- Some numbers here were not saved by the original run:
  - the final ANN's seed-42 epochs;
  - the ROC curves;
  - the training curves.

  They come from refitting the published seed-42 networks. Each refit reproduced the published test AUC to the last digit.
- Comparisons with other model families are left out on purpose: they used that run's own tree models, not the team's results in `../tree-models/`.
- Side-by-side tables across the first pass, data-v2 and data-v3 are left out as well.
