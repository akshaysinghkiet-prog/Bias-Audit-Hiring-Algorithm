# Case Study 5: Bias Audit of a Hiring Algorithm

## Overview

This project audits a binary classification model for differences in outcomes between men and women. It trains a Logistic Regression classifier, evaluates its performance, measures fairness gaps, applies two bias-mitigation techniques, and uses SHAP to explain an individual prediction.

**Important:** The project uses the Adult Census Income dataset to predict whether a person's income is above $50K. This is only a proxy for a hiring decision; the dataset is not real hiring data, and the results should not be interpreted as an audit of an actual hiring system.

## Objective

- Train a classifier to predict the favorable outcome (`income >50K`).
- Treat `sex` as the protected attribute.
- Compare outcomes for men and women.
- Measure fairness before and after mitigation.
- Explain one prediction using SHAP.

## Dataset

The notebook downloads a public copy of the Adult Census dataset from:

`https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv`

The dataset has 15 columns:

`age`, `workclass`, `fnlwgt`, `education`, `education-num`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `capital-gain`, `capital-loss`, `hours-per-week`, `native-country`, and `income`.

The target is `income`, converted to binary labels:
- `1`: income above $50K (favorable outcome)
- `0`: income at or below $50K (unfavorable outcome)

Protected groups used in the notebook:
- Privileged group: Male
- Unprivileged group: Female

## Project Workflow

1. **Import libraries** – Load the Python packages used for data handling, modelling, fairness evaluation, and explainability.
2. **Load and explore data** – Download the dataset and inspect its shape, columns, and summary statistics.
3. **Preprocess data** – Replace `?` with missing values, fill missing `workclass` and `occupation` values using their modes, remove selected columns, and sample 20,000 rows.
4. **Identify groups** – Define men as the privileged group and women as the unprivileged group for this audit.
5. **Train/test split** – One-hot encode categorical features, split the data into training and testing sets, and standardize selected numeric features.
6. **Train model** – Fit a Logistic Regression classifier.
7. **Evaluate model** – Report accuracy and the classification report.
8. **Measure fairness** – Calculate Demographic Parity Difference and Equalized Odds Difference before mitigation.
9. **Mitigation 1: Reweighing** – Apply AIF360 Reweighing to training samples, then retrain Logistic Regression using sample weights.
10. **Mitigation 2: Equalized Odds post-processing** – Adjust the original model's predictions to reduce differences in true-positive and false-positive rates.
11. **Compare results** – Compare accuracy and fairness metrics for the original and mitigated models.
12. **Explain prediction** – Use SHAP to explain the contribution of features to one individual's prediction.
13. **Conclusion** – Discuss the trade-offs and limitations observed.

## Fairness Metrics

- **Demographic Parity Difference:** Difference in the rate of favorable predictions between the unprivileged and privileged groups. A value closer to `0` indicates a smaller gap.
- **Equalized Odds Difference:** Captures the larger difference in true-positive rates and false-positive rates between the groups. A value closer to `0` indicates a smaller gap.

A smaller fairness difference is generally preferable for the corresponding metric, but no single metric fully captures fairness.

## Results Reported in the Notebook

| Model | Accuracy | Demographic Parity Difference | Equalized Odds Difference |
|---|---:|---:|---:|
| Original Logistic Regression | 0.855 | 0.183 | 0.108 |
| Reweighing | 0.845 | 0.083 | 0.156 |
| Equalized Odds post-processing | 0.828 | 0.092 | 0.036 |

### Interpretation

- Reweighing reduced the Demographic Parity Difference, but increased the Equalized Odds Difference.
- Equalized Odds post-processing reduced the Equalized Odds Difference and also lowered the Demographic Parity Difference, while producing the largest accuracy reduction.
- The results illustrate that fairness metrics can move in different directions and that mitigation involves trade-offs.

The notebook also reports that approximately 11% of women and 31% of men in the data have income above $50K. SHAP is used to inspect the features influencing one selected prediction; the notebook notes that `sex` contributes to that prediction.

## Requirements

The notebook uses Python and the following libraries:

- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `aif360`
- `shap`

Install the dependencies in a notebook cell or terminal:

```bash
pip install numpy pandas matplotlib scikit-learn aif360 shap
```

Depending on your environment, AIF360 may require additional system or optional dependencies. If an import fails, consult the AIF360 installation instructions for your operating system and Python version.

## How to Run

1. Open `Bias_Audit_Hiring_Algorithm.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
2. Install the required dependencies.
3. Run the notebook cells from top to bottom.
4. Ensure the environment has internet access so the notebook can download the dataset.
5. Review the fairness comparison table, chart, and SHAP waterfall plot.

## Limitations and Responsible Use

- Adult Census Income is an income-prediction dataset, not a hiring dataset.
- Income is used only as a proxy for a favorable hiring outcome.
- The audit compares groups based on the `sex` field and the group definitions in the notebook.
- Fairness metrics measure specific types of disparities; they do not prove that a model is completely fair or unbiased.
- Mitigation can improve one metric while worsening another, and may reduce predictive accuracy.
- A real hiring system requires relevant, representative hiring data, careful feature selection, broader fairness testing, legal review, and human oversight.
- The notebook's own takeaway is that a real hiring model should not use `sex` or close proxies for it as model inputs.

## Files

- `Bias_Audit_Hiring_Algorithm.ipynb` – Main notebook containing the complete analysis and code.
- `adult.data` / `adult.csv` – Dataset files, if separately included with the project. The notebook itself currently downloads `adult-all.csv` from the public URL above.

---

**Project:** Case Study 5 – Bias Audit of a Hiring Algorithm
