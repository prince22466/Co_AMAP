[Dataset Description](https://www.kaggle.com/competitions/novartis-breastcancer/data)
This dataset covers advanced breast cancer patients treated on Ribociclib-based regimens across an observational registry (STUDYTYPE = 2) and an interventional clinical trial (STUDYTYPE = 1). All training and test patients belong to the Day-99 landmark risk set (PROGRESSDAY > 99): every patient remained under observation past Day 99, and all features stop at Day 99.

Code Competition & Hidden Test Set
Training (train.csv, train/<TABLE>.csv): 1,146 observational patients (STUDYTYPE = 2) with survival outcomes (PROGRESS, PROGRESSDAY), identical during interactive development and rerun scoring.
Test (test.csv, sample_submission.csv, test/<TABLE>.csv): The download contains 6 synthetic placeholder patients (3 STUDYTYPE = 1, 3 STUDYTYPE = 2) exercising the schema, sparsity, and missingness edge cases below. During rerun scoring, test.csv, test/, and sample_submission.csv are replaced by the hidden test cohort of ~920 patients (~574 STUDYTYPE = 2, ~346 STUDYTYPE = 1). Read test files dynamically without hardcoding row counts or IDs.
Train vs. test study shift: Because training contains only STUDYTYPE = 2, THERAPY5 and 59 other study-specific alias columns are all-zero in train.csv yet active for STUDYTYPE = 1 in the hidden test set. Conversely, QRSINTERV and PRINTERV in test/ECG.csv are always missing for STUDYTYPE = 1.
Shared Conventions
USUBJID: Deterministic 16-character lowercase hex patient ID present in every table, linking records within each split.
*DAY columns: Days relative to treatment start (Baseline, Day 0). Negative values precede Baseline; all feature *DAY values are <= 99.
Binary & masked fields: Binary indicators use 0 = No, 1 = Yes unless noted otherwise. Columns marked "masked" use anonymized indices with consistent clinical semantics across train and test.
Files
train.csv

Patient-level baseline characteristics, observation-window safety/history counts, and survival targets (295 columns total, including USUBJID).

STUDYTYPE - 1 = interventional trial, 2 = observational registry (always 2 in train.csv).
ETHNIC - race/ethnicity (1 = Caucasian, 2 = Black, 3 = Asian, 97 = Unknown, 98 = Other).
MENOSTAT - baseline menopausal status (1 = pre-/perimenopausal, 2 = postmenopausal).
AGEGROUP - baseline age bracket (1 = <50, 2 = 50–<60, 3 = 60–<70, 4 = 70–<80, 5 = >=80 years).
STAGEINIT, STAGEBSL - AJCC breast cancer stage at initial diagnosis and Baseline (0 = Stage 0, 1 = IA, 2 = IB, 3 = IIA, 4 = IIB, 5 = IIIA, 6 = IIIB, 7 = IIIC, 8 = IV).
STAGEINITDAY - day of initial diagnosis staging.
META, LOC - baseline metastatic and locally advanced disease indicators.
METALOC[1-6] - metastatic involvement across 6 masked anatomical sites.
RECSTATUS[1-3] - masked tumor receptor statuses (0 = Negative, 1 = Positive).
HISTGRAD - histological tumor grade (1 = well differentiated, 2 = moderately differentiated, 3 = poorly differentiated, 4 = undifferentiated, 99 = Unknown).
AEACNRIB - masked Ribociclib adverse-event dose action (1, 2, or blank if none recorded).
SAECOUNT, SAESOC_[1-17], SAEHLG_[1-41] - observation-window Serious Adverse Event (SAE) total and masked MedDRA System Organ Class (SOC) / High Level Group (HLG) counts (HLG indices 13 and 22 absent). SOC/HLG columns are blank when a patient has no retained coded SAEs, including a small subset with SAECOUNT > 0 whose SAEs fell under rare MedDRA terms pruned during de-identification.
CTCCOUNT, CTCSOC_[1-17], CTCHLG_[1-25] - observation-window CTCAE Grade >= 3 adverse event total and masked MedDRA SOC / HLG counts (SOC/HLG blank when CTCCOUNT == 0).
MHCOUNT, MHSOC_[1-24], MHHLG_[1-72] - baseline medical history total and masked MedDRA SOC / HLG counts (SOC/HLG blank when MHCOUNT == 0).
CMCOUNT, CMATC_[1-70] - observation-window concomitant medication total and masked WHO Anatomical Therapeutic Chemical (ATC) counts (index 65 absent).
THERAPY[1-5] - baseline antineoplastic combination therapies: THERAPY1 = SERD (Fulvestrant), THERAPY2 = non-steroidal aromatase inhibitor (Anastrozole/Letrozole), THERAPY3 = steroidal aromatase inhibitor (Exemestane), THERAPY4 = chemotherapy, THERAPY5 = GnRH analogue (Goserelin).
PROGRESS - target event indicator (1 = documented disease progression, 0 = right-censored without documented progression). train.csv only.
PROGRESSDAY - target days from Baseline to progression or censoring (> 99). train.csv only.
test.csv

Same 293 feature columns as train.csv, excluding PROGRESS and PROGRESSDAY.

sample_submission.csv

Baseline submission aligned with test.csv, filled with 0.0.

USUBJID - patient ID matching test.csv.
prediction - predicted progression risk score (higher = shorter expected progression-free survival).
Longitudinal & Prior-Therapy Tables
Each [train/test]/<TABLE>.csv pair shares the schema below, links via USUBJID, and contains only records through Day 99. Patients may have zero, one, or multiple rows in any table.

[train/test]/VS.csv

Longitudinal vital signs, keyed by (USUBJID, VSTESTDAY).

VSTESTDAY - assessment day.
HRTRATE - sitting heart rate (bpm).
DIABP - diastolic blood pressure (mmHg).
SYSBP - systolic blood pressure (mmHg).
WEIGHT - body weight (kg).
HEIGHT - body height (cm).
[train/test]/ECOG.csv

Longitudinal Eastern Cooperative Oncology Group (ECOG) performance status assessments.

ECOGDAY - assessment day.
ECOG - performance grade (0 = fully active through 4 = completely disabled).
[train/test]/ECG.csv

Longitudinal 12-lead ECG recordings.

ECGDAY - recording day.
QTCFTIME - Fridericia heart-rate-corrected QT interval, QTcF (ms; a few extreme outliers remain unclipped as recorded).
QTINTERV - uncorrected QT interval (ms).
QTINTERCAT - QT interval category (1 = <480 ms, 2 = 480–500 ms, 3 = >500 ms).
QRSINTERV, PRINTERV - QRS duration and PR/PQ interval (ms; always missing in STUDYTYPE = 1).
RRINTERV - RR interval between consecutive beats (ms).
EGHEARTRAT - ECG-derived ventricular heart rate (bpm).
[train/test]/QS1.csv

Longitudinal general cancer quality-of-life scores (EORTC QLQ-C30, 0–100 scale).

QSDAY - questionnaire completion day.
SCORE[1-3] - SCORE1 = global health / quality of life (higher is better), SCORE2 = functional summary (higher is better), SCORE3 = symptom burden (higher = more symptoms).
[train/test]/QS2.csv

Longitudinal breast-cancer-specific quality-of-life scores (EORTC QLQ-BR23, 0–100 scale).

QSDAY - questionnaire completion day.
SCORE[4-5] - SCORE4 = breast-cancer symptom summary (higher = more symptoms), SCORE5 = disease-specific functional summary (higher is better).
[train/test]/PriorMED.csv

Confirmed prior systemic antineoplastic therapy regimens.

PTMEDNAM - masked prior systemic drug class (1–6).
PTMEDSTARTDAY, PTMEDENDDAY - regimen start and end days (PTMEDENDDAY, PTMEDBRESP, and PTMEDREAS are masked to blank when PTMEDENDDAY > 99).
PTMEDSET - clinical setting (1 = adjuvant, 2 = neoadjuvant, 3 = other).
PTMEDBRESP - best tumor response (1 = Complete Response, 2 = Partial Response, 3 = Stable Disease, 4 = Progressive Disease).
PTMEDREAS - discontinuation reason (1 = progression-induced, 2 = non-progression-induced).
[train/test]/PriorRAD.csv

Confirmed prior antineoplastic radiotherapy courses.

RADIOSTARTDAY, RADIOENDDAY - radiotherapy start and end days.
RADIOSET - clinical setting (1 = adjuvant, 2 = neoadjuvant, 3 = other).
RADIOLOC - irradiated anatomical site (1 = Lymph nodes, 2 = Breast, 3 = Brain, 4 = Thorax, 5 = Abdomen, 6 = Other).
[train/test]/PriorSUR.csv

Confirmed prior cancer-related surgical procedures.

SURGERYDAY - surgery day.
SURGERYRESIDIS - post-surgical residual disease status (0 = No, 1 = Yes, 98 = Not applicable, 99 = Unknown).