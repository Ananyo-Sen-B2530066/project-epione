# Explainable Privacy-Preserving Diabetes Readmission Prediction Using Federated Learning

FedMed AI is a local research application for predicting 30-day hospital readmission at discharge. FastAPI serves a calibrated five-client FedAvg neural network; the React dashboard shows the estimate, its validation-cohort percentile, and signed SHAP contributions. Graph RAG retrieves cited literature separately from patient-specific findings, and local Llama generation is restricted to approved statements.

On 15,000 held-out encounters, the deployed model achieved **0.213 average precision** and **0.659 ROC-AUC**. Calibration reduced Brier score from **0.215 to 0.096**. The five sites are simulated; the project does not establish clinical utility, differential privacy, or secure aggregation.

### Run the dashboard

From the repository root, with Python 3.12 and Node.js 22.12+:

```sh
python3.12 -m venv app/backend/.venv
app/backend/.venv/bin/python -m pip install -r app/backend/requirements.txt
npm ci --prefix app/frontend
npm run build --prefix app/frontend
app/backend/.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/workspace**. For frontend development, keep the API running and use `npm run dev --prefix app/frontend`; Vite proxies `/api` to FastAPI. API documentation is available at `/docs`.

**Alternate port:** launch FastAPI with `--port 8001`, then run `FEDMED_API_ORIGIN=http://127.0.0.1:8001 npm run dev --prefix app/frontend`. Restart Vite after changing the proxy target. When opening `/workspace` directly on FastAPI, no proxy is involved.

**Local files required to start the API:** `models/artifacts/dnn_data/{preprocessor.joblib,metadata.json,X_train.npz,X_validation.npz}`, `federated_learning/results/best_federated_model.npz`, and `app/backend/evidence.json`. A ZIP containing only `app/` is insufficient. Keep the repository-relative paths intact. The React build also imports saved experiment summaries from `federated_learning/results/`. Training, evaluation and tests need the additional labeled splits and saved test predictions. Startup verifies the checkpoint and preprocessing SHA-256 hashes against the evidence file.

For local LLM summaries, start Ollama (`ollama serve` if it is not running) and install `ollama pull llama3.2:3b` once. To use a different installed model, set `FEDMED_LLM_MODEL` when starting the API. **Patient Prediction → Predict & explain → Generate explanation** exercises the complete workflow with a synthetic encounter. The LLM receives allowed SHAP statements and matching reviewed literature statements via loopback. The server checks its choices; an unavailable model or invalid response yields a distinctly labelled template. There are no cloud keys or outbound inference requests.

### What the results mean

- **Serving:** `app/backend/inference.py` uses the fitted Experiment B preprocessor and `federated_learning/results/best_federated_model.npz`. The schema exposes 44 editable inputs; eight indicators are derived. Synthetic defaults are visible in the form. The API checks artifact hashes and encoded feature order on startup; only use trusted joblib files. The early-stopped run completed 15 rounds and selected round 11. The 20-round history is a separately labelled archived experiment.
- **Risk:** Logistic calibration is fitted on the validation split only. The held-out test split is used for evaluation; it is not used to choose thresholds. Lower/middle/upper refer to thirds of the validation score distribution, not clinical cutoffs. Calibration does not establish an individual confidence interval.
- **Percentile:** `validation_percentile = 100 × count(validation probabilities ≤ submitted probability) / validation_count`. The API scores and sorts the 15,059 validation encounters once at startup. This rank is neither readmission probability nor individual confidence.
- **Attribution:** Each original categorical one-hot block travels together with its missingness flag. Twelve seeded training references and forward/reverse random permutations approximate interventional Shapley contributions on the calibrated probability scale. Contributions sum to the estimate minus reference mean. Correlated features, reference choice and finite sampling affect the allocation. The global chart averages absolute contributions across 96 seeded validation encounters.
- **Evaluation:** `app/backend/evidence.json` records full-test checkpoint parity, test PR-AUC and ROC-AUC, 300 patient-level bootstrap resamples, Brier scores, calibration deciles and age-group summaries. The compact 32-unit-MLP experiment in `app/backend/benchmark.json` compares centralized training with five-site FedAvg under random patient assignment and age-skewed assignment. It controls architecture and data passes, not optimizer update count. One seed and historical simulated sites do not establish superiority, fairness, or generalizability.
- **Privacy boundary:** Local synthetic research use only. The API processes encounter features in memory on the serving machine; training partitions simulate sites on a single host. Neither FedAvg nor loopback deployment provides formal privacy guarantees. The application has no authentication or hospital deployment controls.

### Reproduce and verify

Use the same Python environment as above. The saved `dnn_data` matrices, metadata, fitted preprocessor, checkpoint and matching early-stopping probability export must be present.

```sh
app/backend/.venv/bin/python -m app.backend.evaluate
app/backend/.venv/bin/python -m app.backend.global_importance
app/backend/.venv/bin/python -m app.backend.benchmark
app/backend/.venv/bin/python -m unittest -v app.backend.test_workflow
npm run lint --prefix app/frontend
npm run build --prefix app/frontend
```

Restart FastAPI after rebuilding evidence or frontend assets. `GET /api/schema` returns supported fields and defaults. `POST /api/predict`, `/api/shap` and `/api/narrative` each accept e.g. `{"features":{"age_midpoint":75,"number_inpatient":2}}`. The narrative endpoint computes its own attributions and does not accept user prompts or browser-supplied explanations.

### Literature retrieval and LLM security

**Graph RAG and local LLM security.** `app/backend/knowledge.py` contains reviewed, page-cited paraphrases from the three papers in `docs/literature/`. The graph covers diabetes encounters, utilization, medication use, comorbidities, readmission and federation methods. The local search index uses TF-IDF, synonym expansion and truncated SVD (latent semantic analysis). Ranking combines cosine similarity (65%) with proximity along reviewed directed relationships (35%). Search results may include adjacent concepts; a patient narrative requires a direct match to a top-three SHAP feature and otherwise omits literature. No literature enters the predictive model.

Use **Knowledge Graph & RAG** to search the index and inspect relationships, or **Patient Prediction → Generate explanation** for separate model and cited study statements. **LLM Security & Robustness** shows process-local counts, not prompt logs. `GET /api/knowledge`, `POST /api/knowledge/search` (`{"query":"previous admissions"}`), and `GET /api/security` expose those views. The query detector is heuristic; free text never reaches Ollama. Only vetted statements can be generated, and the backend attaches citations rather than allowing the LLM to invent them. This is a small, versioned corpus, not a literature search service or clinical guideline.

**Results report:** [FedMed AI Results and Explanations (Word)](docs/final/results-and-explanations.docx) is the only document under `docs/` that is not ignored. The dissertation, slides, screenshots, demo, literature directories, and root project proposal remain local-only. These files are not needed to build or run FedMed AI. The reviewed evidence statements and DOI references used by retrieval are included in [`app/backend/knowledge.py`](app/backend/knowledge.py); the API does not read the source PDFs at runtime.

### Encounter defaults and workflow checks

| Inputs | Fictional starting encounter |
|---|---|
| Overview (4) | Age midpoint 65, 4 hospital days, 1 prior inpatient visit, 12 medications. |
| Admission and demographics (7) | Emergency admission from Emergency Room; discharged to home. Specialty, payer, race and gender are Unknown. |
| Visits, tests and diagnoses (10) | No prior emergency or outpatient visits; 40 lab procedures, 1 procedure, 6 diagnoses. Diagnosis groups 250, 401 and Unknown. Serum glucose and A1C not measured. |
| Medication status (23) | Diabetes medication Yes, change No, metformin Steady; remaining drugs and combinations No. |
| Derived indicators (8) | The three diagnosis groups, payer, race, specialty, glucose and A1C each determine a missingness flag. The form displays these read-only. |

The browser uses the API schema for numeric ranges and categorical choices. The API independently rejects unrecognized fields, invalid categories and unsupported age-band midpoints. Missing input keys use the synthetic defaults, not patient-specific imputations. Inspect a benchmark protocol and round on **Federated Learning** for encounter-weighted aggregation, client loss, and post-round validation metrics. These are measurements from the five-epoch matched benchmark, separate from both the archived 20-round history and the early-stopped deployment.

To repeat the browser acceptance check and refresh the screenshots, start the API, build the dashboard, have Google Chrome and the local Ollama model available, then run:

```sh
uv run --no-project --python python3.12 --with playwright app/frontend/check_workflow.py
```

Set `FEDMED_DASHBOARD_URL` to test a Vite URL instead. The check enters a synthetic encounter, verifies browser validation, injects a failed SHAP request, retries successfully, generates a real Ollama summary, and navigates the explanation, federated and privacy views. Backend tests separately cover invalid requests, prediction parity, SHAP additivity, percentile calculation and language fallback.

## 1. Project overview

This project investigates the prediction of early hospital readmission among patients with diabetes using the **UCI Diabetes 130-US Hospitals dataset (1999–2008)**.

The experiments compare centralized baselines, hybrid ensembles, and simulated federated training. The following sections record the dataset and notebook experiments underlying the application.

The prediction point used in the current experiments is **discharge time**, after discharge-related information is available.

### Main research goals

- Predict whether a patient will be readmitted within 30 days.
- Establish reproducible centralized machine-learning and deep-learning baselines.
- Investigate whether combining complementary models improves predictive performance.
- Extend the DNN to a federated-learning setting.
- Investigate privacy-preserving training and robustness considerations.
- Explain model outputs using feature-attribution methods, including SHAP.
- Keep any language-model-based explanation layer separate from risk calculation: the predictive model and its explanations remain the source of the risk result.

## 2. Dataset

**Source:** UCI Machine Learning Repository — Diabetes 130-US Hospitals for Years 1999–2008.

The original dataset contains **101,766 encounters and 50 columns**.

The data include patient and encounter characteristics, diagnoses, medications, procedures, admission information, and discharge information.

The dataset is subject to its original research-use conditions. Users should consult the UCI dataset page and accompanying documentation for source details and citation requirements.

## 3. Target definition and cohort

The binary target is `readmission_30d`, derived from the original `readmitted` field:

| Original value | Target | Meaning |
|---|---:|---|
| `<30` | 1 | Readmitted within 30 days |
| `NO` | 0 | Not readmitted |
| `>30` | 0 | Readmitted after 30 days |

The original `readmitted` field is not used as a predictor.

### Excluded records

The primary modelling cohort excludes encounters with discharge disposition codes associated with death (11, 19, 20, and 21). This defines the primary estimand as readmission risk among the eligible live-discharge cohort.

After this exclusion:

- Eligible encounters: **100,114**
- Negative class: **88,757 (88.66%)**
- Positive class: **11,357 (11.34%)**

The class imbalance is material. Consequently, accuracy is not treated as the only or primary measure of performance.

## 4. Data preparation and feature engineering

The preprocessing workflow is documented in Notebook 01.

Key steps include:

- Combining the six supplied dataset partitions using `encounter_id`.
- Removing `weight` because it is approximately 96.86% missing.
- Removing constant columns `citoglipton` and `examide`.
- Normalising missing-value markers.
- Representing selected missing categorical information with `Unknown` and explicit missingness indicators.
- Representing unmeasured glucose and A1C results as `Not measured`, with missingness indicators.
- Converting age intervals to midpoint values.
- Mapping admission type, discharge disposition, and admission source IDs using `IDS_mapping.csv`.
- Creating grouped diagnosis representations for the grouped-diagnosis experiment.

Diagnosis grouping uses syntactic code-prefix grouping. It should not be interpreted as a clinically validated ICD chapter mapping.

### Feature experiments

Two feature representations were examined:

| Experiment | Diagnosis representation | Encoded feature count |
|---|---|---:|
| A | Original diagnosis codes | 974 |
| B | Grouped diagnosis codes | 915 |

Experiment B reduces the encoded feature count by 59 columns (approximately 6.06%). Its validation performance was broadly similar to Experiment A. Experiment B was selected as the primary representation for compactness, while the small performance differences were retained as an experimental observation.

The selected representation contains 52 pre-encoding input features:

- 9 numerical features.
- 43 categorical features.

The eight missingness indicators are treated as categorical features.

### Excluded predictor fields

- `encounter_id`
- `patient_nbr`
- `readmitted`
- `readmission_30d` (the target, not a predictor)

`patient_nbr` is retained only for patient-grouped splitting and grouping checks. It is not used as a model input.

## 5. Patient-grouped data splitting

The train, validation, and test partitions are grouped by patient so that encounters from the same patient do not cross partition boundaries.

| Split | Encounters | Patients | Positive cases | Positive rate |
|---|---:|---:|---:|---:|
| Train | 70,055 | 49,307 | 7,906 | 11.29% |
| Validation | 15,059 | 10,566 | 1,771 | 11.76% |
| Test | 15,000 | 10,566 | 1,680 | 11.20% |

No patient overlap was found between the three partitions.

The validation partition is used for model selection and threshold selection. The test partition is reserved for final evaluation and should not be used to tune models, thresholds, or ensemble weights.

## 6. Preprocessing and exported matrices

The preprocessing pipeline is fitted on training data only:

- Numerical features: median imputation and standardisation.
- Categorical features: most-frequent imputation and one-hot encoding.
- One-hot encoding uses `handle_unknown="ignore"` and `min_frequency=20`.

The primary grouped-diagnosis matrices are stored as sparse CSR matrices:

| Split | Matrix shape |
|---|---|
| Train | `(70055, 915)` |
| Validation | `(15059, 915)` |
| Test | `(15000, 915)` |

The matrices contain no missing values. The sparse batch-loading implementation converts only the current batch to dense `float32` tensors for DNN training.

### Exported handoff artifacts

The Notebook 01 export directory is:

`models/artifacts/dnn_data/`

Expected files:

- `X_train.npz`
- `X_validation.npz`
- `X_test.npz`
- `train_metadata.csv`
- `validation_metadata.csv`
- `test_metadata.csv`
- `preprocessor.joblib`
- `metadata.json`

Notebook 03 loads these files rather than repeating preprocessing.

## 7. Centralized machine-learning baselines

The centralized experiments include:

- Logistic Regression
- Random Forest
- XGBoost
- Tuned Random Forest
- Tuned XGBoost

Random Forest and XGBoost tuning used patient-grouped stratified cross-validation and average precision (PR-AUC) as the selection metric.

### Tuned model configurations

**Random Forest**

- `n_estimators=200`
- `max_depth=None`
- `min_samples_split=20`
- `min_samples_leaf=10`
- `max_features=0.5`
- `class_weight="balanced"`

**XGBoost**

- `n_estimators=300`
- `max_depth=6`
- `learning_rate=0.03`
- `subsample=0.7`
- `colsample_bytree=0.9`
- `min_child_weight=1`
- `reg_lambda=10`
- `scale_pos_weight=7.860991651909941`
- `objective="binary:logistic"`
- `eval_metric="aucpr"`

### Validation tuning results

| Model | Validation PR-AUC |
|---|---:|
| Tuned Random Forest | 0.2417 |
| Tuned XGBoost | 0.2524 |

The recorded best cross-validation PR-AUC values during tuning were approximately 0.21976 for Random Forest and 0.22413 for XGBoost.

### Final test results recorded for Notebook 01

Thresholds were selected using validation data; the test set was used for evaluation.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.55 | 0.7347 | 0.1909 | 0.4226 | 0.2630 | 0.6522 | 0.2066 |
| Random Forest | 0.50 | 0.7395 | 0.2031 | 0.4536 | 0.2806 | 0.6663 | 0.2074 |
| XGBoost | 0.55 | 0.7602 | 0.2084 | 0.4077 | 0.2758 | 0.6624 | 0.2128 |
| Tuned Random Forest | 0.45 | 0.7089 | 0.1824 | 0.4589 | 0.2610 | 0.6513 | 0.2071 |
| Tuned XGBoost | 0.55 | 0.7599 | 0.2063 | 0.4018 | 0.2726 | 0.6610 | 0.2113 |

These are the recorded results from the completed Notebook 01 experiment. They should not be mixed with later validation-only hybrid comparisons.

## 8. Explainability: SHAP

SHAP analysis has been completed for the Random Forest and XGBoost models.

Recorded implementation details:

- XGBoost explanations use sparse inputs. Dense-versus-sparse input handling was found to materially affect predictions, so the sparse representation was retained for the relevant explanation workflow.
- XGBoost TreeExplainer raw-value reconstruction was checked, with a maximum reconstruction error of approximately `1.07e-6`.
- Random Forest used an interventional TreeExplainer with a dense background and probability output.
- On a 500-example Random Forest explanation check, the maximum reconstruction error was approximately `0.0036`, with a mean absolute reconstruction error of approximately `0.000039`.

Important features identified across the tree-model explanations included:

- `number_inpatient`
- Discharge disposition
- `number_diagnoses`
- `number_emergency`
- Age

SHAP values explain model behaviour; they do not establish causal relationships.

## 9. Deep-learning model

Notebook 02 implements a feed-forward DNN using PyTorch. Notebook 03 currently contains a DNN training implementation for the hybrid-model workflow.

### Architecture

The network uses the following dense layers:

`915 → 512 → 256 → 64 → 1`

Each hidden layer uses Batch Normalisation, ReLU activation, and Dropout (0.30). The output layer produces a logit for binary classification.

### Training configuration

- Loss: `BCEWithLogitsLoss` with positive-class weighting.
- Optimiser: AdamW.
- Learning rate: `0.001`.
- Weight decay: `1e-4`.
- Maximum epochs: 50.
- Early-stopping patience: 7.
- Model selection metric: validation PR-AUC.
- Batch size: 256 in the current notebook configuration.
- Random seed: 42.

The positive-class weight is computed from the training partition.

### Recorded standalone DNN result

The original standalone DNN experiment on the primary split recorded:

- Best epoch: 3
- Best validation PR-AUC: 0.2461
- Best validation ROC-AUC: 0.6744
- Early stopping: epoch 10
- Validation-selected F1 threshold: 0.5522
- Test accuracy: 0.7320
- Test precision: 0.1910
- Test recall: 0.4304
- Test F1: 0.2645
- Test ROC-AUC: 0.6555
- Test PR-AUC: 0.2082
- Test Brier score: 0.2162

The recorded test confusion matrix was:

`[[10257, 3063], [957, 723]]`

The training history showed decreasing training loss while validation loss increased and validation PR-AUC declined after the best epoch. This indicates overfitting in the standalone DNN experiment. The best validation checkpoint, rather than the final epoch, is retained.

### Partner-machine DNN run

A team partner reported a separate run on a Windows 10 machine with an NVIDIA GeForce RTX 3050 Laptop GPU (6 GB), 15.7 GB RAM, and PyTorch `2.7.1+cu118`.

Reported best validation PR-AUC was `0.2448` at epoch 1; early stopping occurred at epoch 8. Validation PR-AUC declined to `0.1970` by epoch 8 while training loss decreased, again indicating standalone DNN overfitting in that run.

This is a separate run and should be reported separately from the primary Notebook 02 results.

## 10. Device benchmarking

Notebook 03 includes system-information and device-benchmark cells.

The benchmark measures a small DNN training step: forward pass, loss calculation, backward pass, and optimiser update. It includes a warm-up step and reports average time over three measured steps.

### Partner's reported batch-size-64 benchmark

| Device | Average step time | Final loss |
|---|---:|---:|
| CPU | 0.0085 seconds | 0.62644 |
| CUDA (RTX 3050 Laptop GPU) | 0.0105 seconds | 0.60655 |

For this particular small-batch benchmark, CPU was faster. This does not establish that CPU is generally faster than the GPU: device-launch and data-transfer overhead can dominate at small batch sizes. Larger batch-size and full-epoch measurements are needed before selecting a preferred device.

The partner's machine reported 3.44 GB available RAM at the time of the system check. Memory availability should be monitored during larger experiments.

## 11. Current hybrid-model plan and status

Notebook 03 is titled **Hybrid and Ensemble Models for Diabetes Readmission Prediction**. Its documented objective is to investigate two combinations:

### Hybrid A: Random Forest + XGBoost soft voting

Planned method:

- Reuse the tuned Random Forest and XGBoost models.
- Average their predicted probabilities using equal weights initially.
- Select a classification threshold using validation data.
- Compare training and validation PR-AUC and ROC-AUC.
- Report validation precision, recall, F1, and confusion matrix.

### Hybrid B: XGBoost + DNN stacking

Planned method:

- Generate patient-grouped out-of-fold predictions for XGBoost and DNN.
- Use three folds with `StratifiedGroupKFold`.
- Train a regularised Logistic Regression meta-learner on the OOF probabilities.
- Use cross-fitted meta-learner predictions for a more honest training-side evaluation.
- Evaluate the final stack on validation data.
- Select the classification threshold using validation data.

The stacking approach must avoid training the meta-learner on in-sample base-model predictions. Patient groups must remain disjoint between each fold's base-model training and held-out prediction data.

**Status note:** In the currently supplied copy of `03_Hybrid_and_Ensemble_Models.ipynb`, the RF/XGBoost base-model reconstruction, DNN setup/training, system-information cell, and device benchmark are present. The two hybrid implementations and their evaluation cells are still to be added and executed. No hybrid performance result is claimed in this README.

## 12. Evaluation strategy

Because the positive class is approximately 11% of the eligible cohort, the evaluation should emphasise:

- PR-AUC (average precision)
- ROC-AUC
- Precision
- Recall
- F1-score
- Confusion matrix
- Calibration and Brier score where appropriate

Accuracy is reported but should not be used alone.

For overfitting assessment, compare training-side and validation performance. For the stacking model, training-side meta performance should be based on cross-fitted meta predictions, not in-sample predictions from the fitted meta-learner.

Thresholds and model choices are selected using validation data. The test set remains untouched until the final evaluation.

## 13. Repository and notebook guide

The following is the logical project organisation based on the current project files and workflow. File and folder names may differ in the working copy; update this section if the repository layout changes.

| Notebook / folder | Purpose |
|---|---|
| `EDA.ipynb` and `dataset*_eda.ipynb` | Exploratory data analysis of the original dataset partitions |
| `EDA_Dataset/` | EDA-oriented dataset partitions and assembled data |
| `divided_datasets/` | Divided source dataset files |
| `01_target_and_data_split.ipynb` | Target definition, cohort filtering, preprocessing, patient-grouped splits, centralized ML and SHAP workflow |
| `02_Deep_Learning_DNN.ipynb` | Standalone DNN experiment (if present in the working repository) |
| `02_centralized_models/03_Hybrid_and_Ensemble_Models.ipynb` | Reuse exported matrices, reconstruct tree models, DNN training and device benchmarking; hybrid implementations pending |
| `models/artifacts/dnn_data/` | Sparse train/validation/test matrices, metadata, preprocessor and metadata JSON |
| `models/artifacts/hybrid_models/` | Saved tuned base models and planned hybrid artifacts |
| `IDS_mapping.csv` | ID-to-description mappings used in preprocessing |

### Key artifacts currently described by the workflow

- Sparse feature matrices: `X_train.npz`, `X_validation.npz`, `X_test.npz`
- Split metadata: `train_metadata.csv`, `validation_metadata.csv`, `test_metadata.csv`
- Fitted preprocessing object: `preprocessor.joblib`
- Export metadata: `metadata.json`
- Tuned base-model artifacts: `random_forest_tuned.joblib`, `xgboost_tuned.joblib`
- SHAP plots and analysis outputs, where saved by the notebook

Do not commit large datasets, trained model binaries, or patient-level derived files to a public repository unless the project team has checked the dataset licence, institutional requirements, privacy implications, and repository policy.

## 14. Environment and reproducibility

The notebooks use Python and common scientific machine-learning libraries, including:

- NumPy
- pandas
- SciPy
- scikit-learn
- XGBoost
- PyTorch
- SHAP
- joblib
- matplotlib / seaborn (for visualisation)
- psutil (for system benchmarking)

The exact installed versions can differ across team machines. The partner benchmark, for example, used PyTorch `2.7.1+cu118`; the Mac environment reported PyTorch `2.13.0` with MPS available. These environments are not identical, so record software and hardware details with experimental results.

For reproducibility:

1. Use the same exported train/validation/test matrices and metadata.
2. Preserve the patient-grouped split.
3. Keep the random seed fixed where supported (`42` in the current notebooks).
4. Fit preprocessing only on training data.
5. Do not use the test set for tuning or model selection.
6. Record Python, library, operating-system, CPU, RAM, and accelerator details.
7. Save model checkpoints, thresholds, metrics, and experiment configurations.
8. Record failed runs and resource constraints rather than silently discarding them.

## 15. Planned next steps

1. Add and run the RF + XGBoost soft-voting implementation.
2. Evaluate its training and validation performance and generalisation gap.
3. Implement patient-grouped OOF predictions for XGBoost + DNN stacking.
4. Train the Logistic Regression meta-learner using OOF predictions.
5. Evaluate both hybrids against standalone baselines on validation data.
6. Select the final model using validation results only.
7. Perform one final evaluation on the untouched test set.
8. Investigate calibration and decision-threshold behaviour.
9. Extend the DNN to federated learning, initially using FedAvg.
10. Investigate differential privacy and poisoning-robustness methods.
11. Integrate explainability into the privacy-preserving workflow and document limitations.

For federated learning, FedAvg is intended for the DNN. Random Forest and XGBoost are retained as centralized benchmarks; their independently trained tree structures should not be naively averaged as if they were neural-network weights.

## 16. Responsible-use and limitations

This is a research prototype, not a clinically validated medical device.

- The dataset is historical (1999–2008), so care is required when interpreting present-day clinical relevance.
- The outcome is an association-based prediction target, not a causal estimate.
- Diagnosis prefix grouping is a feature-engineering choice, not a clinically validated taxonomy.
- The model is trained on encounters from a particular hospital-data collection and may not generalise to other institutions or populations.
- The positive class is imbalanced; operating thresholds affect the precision/recall trade-off.
- SHAP describes model attribution, not causality.
- Federated learning does not automatically guarantee privacy.
- Differential privacy, if implemented, will require explicit accounting of privacy parameters and utility trade-offs.
- Any external LLM explanation component must not independently calculate risk or invent feature attributions. Patient-identifiable information should not be sent to an external service without appropriate legal, ethical, and technical safeguards.

## 17. Dataset citation

Please cite the original UCI dataset record in project reports and publications:

Strack, B., DeShazo, J. P., Gennings, C., et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. **BioMed Research International**, 2014.

Dataset: *Diabetes 130-US Hospitals for Years 1999–2008*, UCI Machine Learning Repository.

---

**Last updated:** 10 December 2026

**Maintainers:** ADLCS project team
