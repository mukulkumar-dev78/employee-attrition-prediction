# Employee Attrition Prediction

Predicting which employees are likely to leave an organisation, and identifying the factors that drive attrition, using the IBM HR Analytics dataset.

**Live demo:** https://employee-attrition-prediction-ddjinxl6us3c9vyzwuw8t9.streamlit.app/

![App screenshot](assets/app_single_employee.png)

## Results

Evaluated once on a held-out, stratified test set (294 employees, 47 leavers):

| Metric (Left class) | Baseline (SMOTE + XGBoost) | Final model (Logistic Regression) |
|---|---|---|
| ROC-AUC | 0.763 | **0.844** |
| PR-AUC | 0.477 | **0.631** |
| Recall | 0.362 | **0.702** |
| Precision | 0.415 | **0.541** |
| F1 | 0.386 | **0.611** |

5-fold cross-validated ROC-AUC of the final model: **0.848 ± 0.025**.

Employees the model places in the **High** risk band left at a rate of **54%**, compared with **4%** in the Low band.

## Key Drivers of Attrition

- **Increase risk:** overtime (especially at junior job level), frequent business travel, first year at the company, no stock options, Laboratory Technician and Sales Representative roles
- **Decrease risk:** higher income, higher overall satisfaction, longer average tenure per employer, Research & Development roles

## Methodology

1. **EDA:** target imbalance (16.1%), attrition rates by category, numerical distributions
2. **Feature engineering:** removed constant, identifier and noise columns, encoded binary and ordinal fields, and added 10 derived features (income per year worked, promotion-gap ratio, job-hopping rate, overtime × junior level, etc.)
3. **Leakage-free pipelines:** all preprocessing (scaling, one-hot encoding) inside scikit-learn `Pipeline`s; class imbalance handled with class weights instead of oversampling
4. **Model selection:** Logistic Regression, Random Forest and XGBoost compared with 5-fold stratified CV on PR-AUC
5. **Tuning:** grid search over regularisation strength and penalty
6. **Threshold selection:** F1-optimal threshold chosen from out-of-fold training predictions, not from the test set
7. **Interpretation:** model coefficients and SHAP values
8. **Deployment:** the final pipeline is refit on all data by `train.py` and served through a Streamlit app with per-employee explanations and cost-based threshold selection

## Web App

An interactive Streamlit app (`app.py`) puts the model in the hands of an HR user:

- **Single Employee:** enter an employee's details and get an attrition probability, a risk level, and a chart of the factors raising or lowering that employee's risk.
- **Batch Scoring:** upload a CSV of employees, see the risk distribution, and download the scored file (a CSV template is provided).
- **Cost Analysis:** enter the cost of losing an employee, the cost of a retention intervention and its success rate; the app finds the decision threshold that maximises expected net savings.

![Cost analysis](assets/app_cost_analysis.png)

## Repository Structure

```
├── Employee_Attrition_Prediction.ipynb   # Full analysis and modelling notebook
├── app.py                                # Streamlit web app
├── train.py                              # Trains and saves the app model
├── src/
│   └── features.py                       # Feature engineering shared by app and training
├── models/
│   └── attrition_pipeline.pkl            # Trained pipeline used by the app
├── assets/                               # Screenshots for this README
├── data/                                 # Place the dataset here (not tracked)
├── requirements.txt
└── README.md
```

## How to Run

1. Clone the repository and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the app** (the trained model is included):
   ```bash
   streamlit run app.py
   ```
3. **Reproduce the analysis:** download `WA_Fn-UseC_-HR-Employee-Attrition.csv` from [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset), place it in `data/`, and run the notebook.
4. **Retrain the app model** (optional):
   ```bash
   python train.py --data data/WA_Fn-UseC_-HR-Employee-Attrition.csv
   ```

**Google Colab:** upload the notebook and run all cells; when the file dialog appears, upload the CSV.

**Deploy:** push the repository to GitHub, then create a new app on [Streamlit Community Cloud](https://streamlit.io/cloud) pointing to `app.py`.

## Tech Stack

Python · pandas · NumPy · scikit-learn · XGBoost · imbalanced-learn · SHAP · Matplotlib · Seaborn · Streamlit · Plotly

## Limitations

- The dataset is small (1,470 rows) and fictional, created by IBM data scientists; results should be validated on real organisational data.
- With only 47 leavers in the test set, metric estimates carry noticeable variance.
- Possible extensions: probability calibration, cost-based threshold selection, and fairness checks across demographic groups.
