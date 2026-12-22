# LightGBM + SHAP

- LightGBM builds decision trees in sequence, each fixing earlier errors; it trains fast on tabular data.
- Fires are rare, so use class weights, early stopping and probability calibration.
- SHAP splits one prediction into per-feature pushes up or down, using TreeExplainer for tree models.

**Summary:** LightGBM gives the risk score and SHAP gives the reason. SHAP explains the model, not real-world cause.
