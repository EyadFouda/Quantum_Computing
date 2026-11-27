# Q Horizon 2026: Can a small quantum model recognise wine varieties?

This repository is a complete, executed competition study. It compares a four-qubit quantum kernel classifier with an ordinary RBF support-vector classifier. Both main models receive the same four summaries of the same 13 measurements. A separate ordinary model uses all 13 measurements.

The main quantum result is 96.33%, versus 96.06% for the matched ordinary model. The ordinary model with all measurements scores 98.05%. These are means over ten outer test folds. The small matched-model difference is not evidence of reliable quantum advantage.

## Run the project

Tested with Python 3.12.14. Python 3.12 is recommended. Internet is needed to install packages, then the experiment runs locally without an IBM account, API key, paid quantum machine or dataset download.

Open a terminal in this folder:

```bash
python -m pip install -r requirements.txt
python experiment.py --check
python experiment.py --out results_rerun
python verify_results.py --candidate results_rerun
```

The full study took about 18 seconds in the preparation environment. Your computer may take longer. Do not compare this figure with quantum-hardware execution time. `--quick` runs one outer fold for troubleshooting only and must not replace the full study. `results/` preserves the original measured outputs used in the report. Timing varies between runs; the verification compares scores, selected settings and predictions, not timings.

## Notebook

`Q_Horizon_Experiment.ipynb` is an executed notebook with explanations and real outputs. Keep it next to experiment.py and the results folder. Install the optional notebook packages with `python -m pip install -r requirements-notebook.txt`, then open it in Jupyter or VS Code. Run all cells from top to bottom. The notebook reruns the full study into `results_rerun/` and compares it with the supplied results.

For Google Colab: upload the project ZIP into the Files pane, unzip it, change into its Q_Horizon_Team_Pack folder, install requirements.txt, then run experiment.py. Do not upload only the notebook without its accompanying files.

## Files

- `experiment.py`: data preparation, real Qiskit circuits, tuning and evaluation.
- `verify_results.py`: checks the saved scores against the predictions and optionally checks a rerun.
- `requirements.txt`: exact tested runtime versions. `requirements-notebook.txt`: optional notebook tools.
- `data/wine.csv`: attributed copy of the built-in public dataset, for inspection.
- `results/protocol.json`: fixed study design. `partitions.json`: exact train/test row numbers.
- `results/fold_results.csv`: every fold, chosen setting and runtime.
- `results/validation_scores.csv`: all nine candidates per tuned model and fold.
- `results/predictions.csv`: every held-out prediction, including wrong ones.
- `results/summary.csv` and `metadata.json`: aggregate results, versions and checks.
- `figures/`: actual result charts and prediction-count charts.
- `Competition_Report.pdf`: exactly four pages. `Report_Text.md`: editable report content.
- `Team_Guide.pdf` and `Team_Guide.md`: plain explanation, exact roles, timetable and questions.
- `Presentation_Script.md`: the five-minute script with four speakers, plus backup answers.
- `SOURCES.md`: dataset, documentation, package credit and honest AI disclosure.
- `SUBMISSION_CHECKLIST.md`: final actions that the registered team must complete.

Editable slide deck: https://chatgpt.com/space/page_a3d359e1610c81919b9547339cedeb91
The deck contains six main slides for a five-minute talk and two backup slides. Export/download it as PowerPoint through the presentation interface for submission. It is separate from this ZIP.

## How the comparison works

We use two independently shuffled, stratified five-fold divisions (seeds 42 and 2026). In every outer test fold, about 80% of samples are available for training and 20% are held out. Three inner training/validation folds select settings using only the training portion. Scaling, four-component PCA with whitening, and tanh transformation are learned or applied inside each fold. Both main models use exactly the same resulting four values. Test rows never influence the fitted scaler, PCA or setting selection for their prediction.

Each tuned model gets nine setting combinations and the same validation divisions. C is chosen from 0.1, 1 and 10. Quantum angle scale is pi/4, pi/2 or pi; ordinary RBF gamma is 0.1, 1 or 10. The best average validation macro-F1 chooses a setting, with first-listed settings breaking exact ties. Macro-F1 gives each cultivar equal weight and accounts for both missed and wrongly assigned samples. Accuracy is the fraction correctly assigned.

Main quantum circuit: four RY rotations, a chain of three CZ links, then four more RY rotations using the same input. Qiskit computes an exact 16-amplitude quantum state for each sample. Its squared overlap with other states is the similarity score supplied to SVC(kernel='precomputed'). The circuit is fixed apart from a validation-selected scale. The classical SVC is trained on labelled examples. This is a quantum kernel classifier, not a variational circuit with trainable gates.

Secondary experiments compare a single RY layer, RY followed by RZ, and two RY layers without links. A matched-settings comparison removes only the links from the main circuit. The separate 13-measurement ordinary model uses training-only standardisation and its own nine-candidate tuning budget. It tests the practical cost of compressing the data. A constant most-common-class prediction is included as a floor.

## Limits you must be able to explain

This is an old, small, relatively easy public benchmark, not a production wine analyser. Each row is tested twice; the 356 prediction events are not 356 independent samples. Test folds share training data, so fold standard deviations describe variation and are not confidence intervals or significance tests. The full-13 baseline changes both retained information and preprocessing, so its improvement is consistent with information loss but does not isolate PCA as the sole cause. The four-component variance retained is about 73.0–74.6% before tanh; this is not a measure of predictive information.

Simulation is exact and noiseless. No physical quantum processor, finite-shot sampling or hardware noise was tested. Four qubits are easy to simulate on an ordinary computer. No speedup, general quantum advantage or universal entanglement benefit is claimed. Multiple circuit ablations are exploratory; the main linked-circuit comparison was fixed in advance.

## Before submitting

Read the organisers' starter material, add the four registered names, confirm actual contributions and preserve the AI disclosure. Reproduce the results and rehearse the talk. The attached competition brief gives 28 November 2026 at 23:59 Cairo time as the deadline but contains no working submission link. Obtain that link from the organisers' original email. The closing talk is on 30 November at AUC New Cairo.
