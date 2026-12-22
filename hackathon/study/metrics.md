# Evaluation metrics (PR-AUC, IoU)

- PR-AUC summarises precision against recall and suits rare events; compare it with the share of positives, which is the no-skill baseline.
- IoU is the overlap of predicted and observed burned cells divided by their union.
- Also check calibration, and always show a simple baseline next to our score.

**Summary:** Accuracy is misleading when fires are rare. Report PR-AUC for risk, IoU for spread, and what each error costs.
