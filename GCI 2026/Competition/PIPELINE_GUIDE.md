# Pipeline Guide: `HomeCredit_AUC_pipeline.ipynb`

Companion to the notebook. Use it if you get stuck on any step.

**Result:** ~0.769 out-of-fold AUC (5-fold, train set). Your earlier best was 0.767.
**Not 0.80.** This data has only the application table. See "Why not 80+" at the end.

---

## 1. Quick start

1. Put `train.csv`, `test.csv` (and optionally `sample_submission.csv`) in one folder.
2. Install packages: `pip install lightgbm scikit-learn pandas numpy scipy`
3. Open the notebook. In **cell 0 (Config)** set:
   - `DATA_DIR` to your data folder (on Kaggle: `/kaggle/input/<dataset-name>`)
   - `OUT_DIR` to where you want `submission.csv`
   - `QUICK = True` for a smoke test (~3-5 min, AUC ~0.767), then `QUICK = False` for the real run (~15-40 min depending on cores).
4. Run all cells top to bottom. The last cell prints `all checks passed` when the submission is valid.

| Setting | QUICK=True | QUICK=False |
|---|---|---|
| Folds | 3 | 5 |
| Learning rate | 0.1 | 0.025 |
| Expected AUC | ~0.767 | ~0.769 |

---

## 2. What each section does

| # | Section | What it does | Gain (single LightGBM) |
|---|---|---|---|
| 1 | Load data | Stacks train and test into one frame `df` so label-free features see all rows | n/a |
| 2 | Base features | Cleaning (`DAYS_EMPLOYED==365243` becomes NaN), EXT_SOURCE stats, ratios | baseline 0.7605 |
| 3 | Implied rates | Solves the annuity formula for the interest rate at terms 6-60 months | +0.0025 |
| 4 | Product profiles | Groups borrowers by `ANNUITY/CREDIT` code; adds group means and each borrower's deviation | +0.0007 |
| 5 | Sibling link | Detects same-person repeat applications from birth/registration/ID day offsets | +0.0011 |
| 6 | Nested target encoding | Encodes product codes and link key inside each CV fold (leak-safe) | +0.0031 |
| 7 | Models | Three LightGBMs (standard, extra-trees, different seed/colsample) | |
| 8 | Stack | Logistic regression over the three models' logits; writes `submission.csv` | +~0.001 |
| 9 | Checks | Validates probabilities, row count, ID order | n/a |

### The key discovery
`AMT_CREDIT / AMT_ANNUITY` takes only ~25k distinct values over 232k loans, and default risk
swings sharply between neighbouring values (e.g. 1.5% at ratio 14.25 vs 18.7% at 14.75).
It behaves like a hidden product catalog. Target-encoding it alone gives AUC 0.67, higher than
the best raw feature (`EXT_SOURCE_2`, 0.658). Tree histograms blur these thin bands, so an
explicit encoding recovers signal the trees miss.

### Why nested target encoding?
Encoding a row with its own label leaks the answer. So for each outer CV fold:
- **training rows** are encoded using inner out-of-fold splits (never their own label);
- **validation and test rows** are encoded from the whole outer-training set.

Do not replace this with a plain `groupby().mean()` over all of train. The CV score would
look better but the leaderboard score would drop.

---

## 3. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError: train.csv` | Wrong `DATA_DIR` | Print `os.listdir(DATA_DIR)` and fix the path |
| `ModuleNotFoundError: lightgbm` | Not installed | `pip install lightgbm` |
| Kernel dies / out of memory | ~3 GB needed (232k rows x ~110 cols) | Close other apps; use a machine with 4+ GB; or lower `FOLDS` |
| Very slow | Few CPU cores | Use `QUICK=True`, or raise `LR` to 0.05 (costs ~0.0005 AUC) |
| `RuntimeWarning: divide by zero` in section 3 or 4 | Zero annuity/credit in some rows | Harmless; the NaN/inf values are handled by LightGBM |
| `ValueError` about categorical dtype in LightGBM | pandas version quirk | Run section 2 again from the top so `CATS` become `category` dtype |
| `AssertionError: row order differs from sample_submission` | Your submission order differs | Merge on `SK_ID_CURR`: `sub = ss[['SK_ID_CURR']].merge(sub, on='SK_ID_CURR')` |
| OOF AUC far above 0.77 (e.g. 0.85) | Leakage was introduced | You edited the TE or CV code. Restore section 6 exactly |
| OOF AUC a bit below 0.769 | Normal variation, or QUICK mode | Run `QUICK=False`; results vary by about +/-0.001 with seeds |
| Different numbers from mine | LightGBM version / thread count | Expect differences in the 4th decimal |

### Checking a section worked
Print these after the matching section:

- Section 2: `X.shape` should be `(232702, 49)`.
- Section 3: `R.shape` should be `(232702, 17)`.
- Section 4: `G.shape` should be `(232702, 38)`.
- Section 5: `XG.shape[1]` should be `105`, and `(XG.LINK_N>1).sum()` should be `6270`.
- Section 7: each fold line should show AUC around 0.76-0.77.

(These shapes are for the provided files. Different data means different numbers.)

---

## 4. Where to tune next

- **Seeds:** add more `cv_te` calls with new seeds and add them to `PRED`; the stack picks them up automatically. Expect +0.0005 or less.
- **Smoothing:** `SM` controls target-encoding smoothness (default 20). Try 10 or 40 for the product codes.
- **Resolutions:** the `KEYS` dictionary holds the rounding levels (`t1`, `t2`, `p3`, `p4`). I tested adding product x segment keys (code x occupation, education, etc.); they *hurt* (0.7664 vs 0.7669), so they are not included.
- **More models:** CatBoost or XGBoost with the same `XG` + TE features would add diversity. I did not run them because of CPU limits; expect +0.001 at most.

---

## 5. Honest limits: why not 80+

- The measured gains were each +0.001 to +0.003, and the product signal is saturated.
- This data has only the application table, and `EXT_SOURCE_1` is missing for 69% of rows (about 56% in the public competition data), so there is less signal available.
- On application data alone, ~0.77-0.78 is a realistic ceiling.
- The realistic route to 0.80 is the other Home Credit tables (bureau, previous applications, installments, POS/credit-card balance), which are not in the files provided. If you get them, aggregate per `SK_ID_CURR` and join onto `df` before section 6; the rest of the pipeline stays the same.
- Scores here are **out-of-fold on train**. Leaderboard scores can differ slightly.

---

## 6. What I tried that did not work

| Idea | Result |
|---|---|
| Frequency counts of amounts/dates (train+test) | no gain (0.7625 vs 0.7630) |
| Product x segment target encodings | hurt (0.7664 vs 0.7669) |
| Pairwise ratio/difference screening for other hidden codes | nothing comparable to `ANNUITY/CREDIT` |
| Row-ID ordering as a signal | AUC 0.503, no leak |
