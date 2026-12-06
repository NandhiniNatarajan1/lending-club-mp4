# ANN results since data-v3: the stopping-rule fix and what it changed

*Mini-project 4, 6 December 2026. Digest of [teammate_data_v3_comparison.md](teammate_data_v3_comparison.md) (B2) and [lending_club_first_pass_results.md](lending_club_first_pass_results.md) (5.4).*

**Why the ANN was rerun.** The ANN is scikit-learn's `MLPClassifier` with `early_stopping=True`, which stops once the *accuracy* on a 10% validation split has not improved for 10 epochs and keeps the best epoch's weights. With so few bad loans, almost no predicted probability crosses 50%, so accuracy barely moves and the network usually kept its first epoch's weights: it was barely trained, and its results depended on the random seed. On data-v3 it trailed every other family by 0.019–0.032 AUC, and dropping FICO appeared to *raise* its AUC by 0.015 (p = 5 × 10⁻¹⁹).

**The fix, and how it was checked.** `MLPStopOnLogLoss` trains the same network one epoch at a time and stops when the log-loss on a stratified 10% validation split has not improved for 10 epochs (at most 100), keeping the best epoch's weights; log-loss registers every improvement in the predicted probabilities. Each rule was tuned by its own search (same space, 12 candidates), then both were fitted with six seeds (42, the published fit, and 1–5) on every feature set, and XGBoost on two feature sets as a benchmark. Both analyses were rerun.

*Cells: sklearn's rule → log-loss rule; seed 42 (six-seed mean in brackets); "others": the other four families.*

| | data-v3 (4.6% bad) | First pass (12.6% bad) |
|:---|:---|:---|
| Epoch kept | 1st in 48 of 54 refits → 5th–50th in all 45 (median 16th) | 1st in 20 of 30 refits → 3rd–38th in all 25 (median 5th) |
| Network chosen | (32), α 0.001, learning rate 0.003 → (64, 32), α 0.09, learning rate 0.0003 | (128, 64), batch 256 → the same, batch 512 |
| CV AUC | 0.6940 → 0.7012 | 0.6666 → 0.6701 |
| Test AUC, all features | 0.6824 → **0.7044** | 0.6751 → **0.6762** |
| Against the other four | last → beats logistic regression (+0.003), ties random forest, trails AdaBoost (−0.003) and XGBoost (−0.010) | ties XGBoost and logistic regression, beats AdaBoost, before and after |
| Widest seed spread | 0.018 → 0.006 (XGBoost 0.001) | 0.012 → 0.005 (XGBoost 0.003) |
| AUC lost without FICO | −0.0152 (−0.0051) → +0.0018 (+0.0003); others 0.0000 to +0.0012 | +0.0105 (+0.0052) → +0.0014 (+0.0019); others +0.0001 to +0.0027 |
| AUC lost without the grade | +0.0073 (+0.0143) → +0.0186 (+0.0181); others +0.015 to +0.023 | +0.0135 (+0.0094) → −0.0006 (+0.0022); others −0.0055 to +0.0026 |
| Out of time | not run: the team's split is already by date | 0.6404 → 0.6460, still last (others 0.648–0.654) |

**What changed in the conclusions**

- **data-v3: the ANN goes from last to mid-table** (+0.022 test AUC) and now reacts to removing a score like the other families. Its apparent gain from dropping FICO came from the old rule and the seed: across six seeds it ranged from a 0.015 gain to a 0.002 loss.
- **First pass: "the ANN is the least robust family" is withdrawn.** Its losses without FICO (0.011) and the grade (0.014), the largest of any family, came from sklearn's rule and from seed 42, the worst of six seeds for both. With the log-loss rule they are 0.0014 and −0.0006 (p = 0.46 and 0.79), within the other families' range.
- **Out of time, the first-pass ANN is still the weakest family:** it falls most from the random split (0.030, against 0.012–0.024) and loses most without the grade (0.0054, p = 0.001). Only seed 42 was fitted out of time.
- **Only the no-score ensembles, which contain the ANN, changed downstream.** XGBoost is still the champion in both analyses, and every other number reproduced exactly. data-v3's average of four models rose from 0.6922 to 0.6949 test AUC. The first pass's selected ensemble moved from 0.6625 to 0.6630, and at 70% approval its book is 9.0% bad (was 9.1%).

**Caveats**

- DeLong's test treats a fitted model as fixed, so it cannot see seed noise: the v3 FICO result was highly significant yet an artefact. Even now the seed moves the ANN's lead over logistic regression on data-v3 between 0.0002 and 0.003.
- The data-v2 review's ANN numbers still use sklearn's rule and were not rerun (a note at its top says so).
- Any later network should also stop on validation loss or AUC, not accuracy, and be reported over several seeds.
