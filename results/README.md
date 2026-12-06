# Preliminary results (log-checked)

- `ipc10_reported.csv`: original research-summary values, rounded to two decimals; includes the paper reference benchmark, which has not been independently verified here.
- `ipc10_verified_final.csv`: seven local experiments, final logged validation at epoch index 299 (300 completed epochs).
- `ipc10_validation_history.csv`: 49 logged validation points at epoch indices 0, 50, 100, 150, 200, 250 and 299. Accuracy = 100 minus logged error percentage.
- `validation_evidence.md`: selected original validation log lines and source-file SHA-256 hashes. Full logs and checkpoints are not included.

The seven local Top-1 values agree with the research summary to its reported rounding. These are historical single-run records, not new results or an independent reproduction. No seed variability or statistical significance is established. Data integrity, mapping across all classes and the evaluation implementation have not been independently verified. The local loader prints the first class directory's file count, not total dataset size; actual class counts have not been audited here.
