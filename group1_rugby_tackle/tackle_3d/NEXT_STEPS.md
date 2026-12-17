# Next steps: carrier injury-load ML (group 1, 3D tackle)

Updated 2026-12-16. Goal: from how a carrier is tackled (tackler technique / angle / speed / mass) predict the load he receives,
then rank which body region is most at risk. All simulator forces are NOT calibrated (sim 7-15 kN vs 1.6-5.3 kN measured): compare, don't quote kN.

## Where we are
- `tackle3d_dataset.py`: one row per tackle = the carrier (`CARRIER_ONLY = True`), tackler inputs in `t1_*, t2_*, t3_*` columns, `no_contact` flag.
- Main dataset: `outputs/tackle3d_dataset_3.csv` (2000 cases, SEED=3, 141 min). `outputs/` is git-ignored: regenerate with
  `N=2000, SEED=3, WORKERS=16` or copy the CSV over by hand. 4 cases had no contact (cases 644, 715, 798, 1033), dropped by `clean_data.py`.
- `clean_data.py` -> `outputs/clean/*_clean.csv` + `cleaning_log.txt`, `outlier_report.csv`, `corr_pairs.csv`.
  Outliers are only reported (they are real physics). Check case 1567 (`neck_xBW` = 42.6 BW) before trusting neck loads.
- `train_models.py`: 12 models x 7 targets, same split/CV -> `outputs/ml2/` (r2_test.csv, heatmap, best model per target).
  Log target only for `head_g`, `hic15`; per-region forces use the raw value (log + expm1 blew up the linear models on zero-heavy forces).
- `add_risk_flags.py`: load / reference tolerance (femur 7.59 kN, shoulder 2.9 kN, HIC15 700) / `CAL` 2.5 -> `risk_*`, `possible_injury`.
  Only 6% of cases exceed a reference (mostly shoulder). Chest (needs deflection) and neck (needs Nij / moment) have no usable criterion yet.
- Results (R2 test): total force 0.74, head_g 0.69, thigh/knee 0.70, chest 0.64, hic15 0.52, shoulder 0.39, head force 0.33. ExtraTrees best on almost all.
  Linear models 0.45-0.6 on total force, so the relation is non-linear.
- `train_carrier.py` is the first quick RF/HistGB test (superseded by `train_models.py`).

## Done 2026-12-16 evening on the first PC (code written, NOT run: tackle3d_dataset_3.csv is only on the 16-worker PC)
- Step 1: `train_models.py` model **13 Hurdle(ExtraTrees)** = P(hit) x force-if-hit, trained on raw y. `python train_models.py --check` = synthetic self-check (passes).
- Step 2: `tune_models.py` = RandomizedSearchCV (train part only, same split / transforms as train_models) for RF, HistGB, ExtraTrees, MLP, Hurdle
  -> `outputs/ml2/tuned.csv`; replaces `models/<target>.joblib` only if CV improves. Run `train_models.py` first (it reads `metrics_long.csv` for the "gain" column).
- Step 3: models **14 XGBoost**, **15 LightGBM** in `train_models.py` (+ search spaces in `tune_models.py`); optional import, skipped if not
  installed. Added to `requirements.txt` (xgboost 3.4.1, lightgbm 4.7.0): run `pip install -r requirements.txt` again. Self-check passes.
- Step 4: `train_risk.py` = (A) per-region risk flag (ratio >= 1) with class weights, threshold picked on out-of-fold TRAIN
  predictions, reported precision / recall / F1 / PR-AUC vs base rate; (B) top region (argmax ratio, 3 classes), balanced accuracy +
  confusion matrix. Labels computed from the clean CSV with add_risk_flags.REGIONS. `--check` passes. -> outputs/ml2/risk_*.csv
  **add_risk_flags.py CAL 2.5 -> 1.0** (forces are calibrated now): many more cases will be flagged than the old 6 %; rerun it.
- Step 5 (force part): `calibrate.py` = contact calibration vs Seminati et al. 2015 ISBS (50 kg bag at 4.06 m/s into a standing tackler,
  1.96 +- 0.26 kN). Sweeps BODY_K x BODY_C x SPHERE_SCALE (new knob in tackle_3d.py). After it: new BODY_* values -> new dataset with a new SEED,
  then rerun clean_data / train_models / tune_models. `calibrate.py --validate <csv>` compares head g with mouthguard data (verify Field 2023 numbers).
- **Calibration run (60 runs, <1 min): the current constants are already calibrated** (fit to bag IMU 8.8 g; see calibrate.py FIT_ON).
  dataset_3 stays valid: NO dataset rebuild. Run order now: `calibrate.py --validate outputs/tackle3d_dataset_3.csv` -> `train_models.py` -> `tune_models.py`.

- 2026-12-16 late: **learning curve** `python train_models.py --learning-curve [clean.csv]` -> `outputs/ml2/learning_curve.png/.csv`,
  `learning_curve_verdict.csv` (R2 gain per doubling of cases; > 0.02 = more cases still pay off). **Run it on dataset_3 (2000)** to decide on 10k.
- Fix: `MLPRegressor(hidden_layer_sizes=...)` by keyword (sklearn 1.10 made `loss` the first positional arg -> crash).
- Trial run on the first PC (150 cases, SEED 10, file `tackle3d_dataset_trial150.csv`, not in git): 0 failures, 45 s/case on 7 workers.
  - head g vs mouthguards (>= 10 g rows): sim median 25.2 g vs 21.5 g; carrier median 20.6 vs 22.9 g. Promising, confirm on 2000.
  - R2 test (30-case test set, noisy): head_g 0.67 (Hurdle), hic15 0.74 (LightGBM), total 0.69 (HistGB), shoulder 0.62 (XGBoost).
  - Risk (CAL 1.0): shoulder 23 % flagged (F1 0.67), thigh/knee 9 %, head 0 % (HIC never > 700 -> head drops out of the risk model).
    Odd: tackler technique "shoulder" gave 0 % carrier-shoulder flags (check where the tackler's shoulder lands).
  - Learning curve still rising on almost every target at 120 train cases.

## Priority to raise the project's value (agreed list, 2026-12-17)
1. Read Cazzola / Silvestros OpenSim tackle papers (overlap?) and fix ONE research question tied to practice
   (e.g. tackle direction x number of tacklers vs carrier risk; link to World Rugby lowering the tackle height).
2. SHAP / partial dependence on dataset_3: which inputs drive each load (no new sims needed).
3. Concussion-relevant head criteria: head rotational acceleration (`head_rad_s2` already in CSV), BrIC; HIC alone flags nothing.
4. Head position setting (head beside vs in front of the carrier); real injury rate 69.4 vs 2.7 per 1000 tackles = strong realism check.
5. Neck moment / Nij output (needs model change = new dataset); investigate case 1567 neck 42.6 BW.
6. More validation: running tackle into a bag (4-5 kN, later Seminati work), fall direction vs video, head g distribution on 2000+.
7. Streamlit demo app (type tackle -> predicted load / risk).

## Done 2026-12-17 on the first PC (priority items 2-7, code + short tests only)
- **explain.py** (item 2): SHAP grouped importance (groups x targets heatmap), top-10 features, attack-direction polar sweep
  per technique (real speeds + closing speed FIXED = pure side effect). `--check` passes. Trial-150 result: closing speed /
  momentum 36-62 % of |SHAP|, technique 13-34 %, angle mostly through closing speed (worst = head-on).
- **Head / neck criteria** (item 3): tackle_3d.py now records head angular velocity (head frame) and neck axial force + flexion
  moment -> new columns `head_w_peak, bric, neck_nij, neck_tension_N, neck_compression_N, neck_flexion_Nm, neck_extension_Nm`
  (BrIC Takhounts 2013 critical values; Nij FMVSS 208 Hybrid III intercepts; rag-doll neck = relative load).
  `python tackle_3d.py --check` = criteria self-check. add_risk_flags: regions `brain_rot` (BrIC >= BRIC_LIMIT 0.5, self-set:
  CHECK the paper) and `neck` (Nij >= 1); skipped automatically for older datasets. bric / neck_nij join TARGETS if present.
  feature_columns excludes head_* / neck_* / bric (no leakage).
- **Head position** (item 4): tackler `head_pos` = "front" (old default: body centre aimed at the carrier, head leads) or
  "beside" (head HEAD_CLEAR 0.35 m to the tackler's left of the carrier's chest line, right shoulder leads). Dataset draws
  it per tackler (`HEAD_POS`), clean_data adds `t*_head_beside`. Head-on test (85 kg tackler 5 m/s, carrier 3 m/s):
  tackler Nij front -> beside: shoulder technique 1.18 -> 0.15, dive 2.10 -> 0.25; BrIC 0.78 -> 0.29, 0.88 -> 0.50;
  tackler head contact 6.6-6.8 kN -> 0-0.5 kN. Same direction as real injury rates (69.4 vs 2.7 / 1000 tackles).
  This also explains the old "shoulder technique -> 0 % carrier shoulder flags": with head in front the head hits first.
- **Running check** (item 6): `calibrate.py --check-running` (45 kg bag at rest, tackler runs in, calibrated constants):
  2/3/4/5/6 m/s -> 1.9/3.1/4.5/5.9/7.5 kN; 4-5 m/s matches the later Seminati 4-5 kN (5.3 +- 1.0). Set RUN_REF_SPEED once the
  paper's approach speed is read.
- **app.py** (item 7): Streamlit demo (carrier + 1-3 tacklers, technique, head position, direction -> predicted loads,
  risk table, direction sweep). `streamlit run app.py`; `python test_app.py` = headless AppTest (passes on trial models).
- Fix: train_models.py runs through `import train_models` so the pickled Hurdle class loads elsewhere (was __main__.Hurdle).
- requirements.txt: + shap 0.54.1, streamlit 1.66.1.
- **A new dataset is needed** for head position + BrIC/Nij (dataset_3 and trial150 are all head "front", no bric/nij columns).
  Suggested: N 2000-10000 (decide with the learning curve on dataset_3), new SEED, then clean -> risk flags -> train_models
  -> train_risk -> explain -> tune_models.

## Planned (in this order)
1. **Two-stage (hurdle) model** for zero-heavy targets (shoulder 35% zero, head force 59%, shank 71%): classify hit / no-hit, then regress the hit cases.
2. **Hyperparameter tuning** of the top models (ExtraTrees, HistGB, RandomForest, MLP): `RandomizedSearchCV` inside the same CV, no test-set peeking.
3. **XGBoost / LightGBM** as extra models (needs `pip install`, ask before installing). MLP is weak at default settings (scaling / more epochs).
4. **Region-at-risk classifier**: target = `risk_top_region` (or argmax of the risk ratios). Only 6% positive: use class weights, report precision/recall, run more cases (4000+) if needed.
5. **Make the loads comparable to injury criteria**: add chest deflection and neck moment to `tackle_3d.py` output (needs model change = new dataset, never mix with old runs), and force calibration (`BODY_K`, `BODY_C`, sphere size) against measured tackle forces.
6. **Read the source papers in full** (Marth 2002 shoulder, femur 7.59 kN / FMVSS 208, Nij, chest deflection) before quoting any threshold in a report; check overlap with Cazzola / Silvestros OpenSim tackle work.
7. Student pack: one-page column glossary (targets vs features), update `AI_CONTEXT.md`, optional prediction script (type tackle parameters -> predicted loads).

## Rules to keep
- Repo stays PRIVATE; commit / push only when asked; long runs (> a few min) need the user's go-ahead.
- Don't change model constants (`BODY_K`, `BODY_C`, `JOINT_KC`) between dataset runs; use a new `SEED` for each new dataset.
- Split train/test by `case`; every cleaning step inside the sklearn Pipeline (fit on train only).
- Results are relative load, not real injury.

## On a new machine
```
git clone https://github.com/chestertood/Opensim_ML   (or git pull)
cd Opensim_ML/group1_rugby_tackle
py -3.12 -m venv .venv
$env:PYTHONUTF8=1; .venv\Scripts\python -m pip install -r requirements.txt   # PYTHONUTF8 needed: Thai comment in requirements.txt breaks pip on cp874
cd tackle_3d
..\.venv\Scripts\python tackle3d_dataset.py     # settings box at the top (N, SEED, WORKERS); 2000 cases ~2.3 h on 16 workers
..\.venv\Scripts\python clean_data.py
..\.venv\Scripts\python train_models.py
```
