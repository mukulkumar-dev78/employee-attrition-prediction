"""Feature engineering shared by training, the notebook and the Streamlit app."""
import numpy as np
import pandas as pd

DROP_COLS = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber",
             "DailyRate", "HourlyRate", "MonthlyRate", "Attrition"]
CAT_COLS = ["Department", "EducationField", "JobRole", "MaritalStatus"]

# Raw input fields the model needs (everything else in the source CSV is ignored)
RAW_FIELDS = [
    "Age", "BusinessTravel", "Department", "DistanceFromHome", "Education", "EducationField",
    "EnvironmentSatisfaction", "Gender", "JobInvolvement", "JobLevel", "JobRole",
    "JobSatisfaction", "MaritalStatus", "MonthlyIncome", "NumCompaniesWorked", "OverTime",
    "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel",
    "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
]


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Clean raw HR records and add engineered features."""
    d = data.drop(columns=DROP_COLS, errors="ignore").copy()

    d["OverTime"] = (d["OverTime"] == "Yes").astype(int)
    d["Gender"] = (d["Gender"] == "Male").astype(int)
    d["BusinessTravel"] = d["BusinessTravel"].map(
        {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2})

    d["LogIncome"] = np.log1p(d["MonthlyIncome"])
    d["IncomePerYearWorked"] = d["MonthlyIncome"] / (d["TotalWorkingYears"] + 1)
    d["YearsPerCompany"] = d["TotalWorkingYears"] / (d["NumCompaniesWorked"] + 1)
    d["SatisfactionScore"] = d[["JobSatisfaction", "EnvironmentSatisfaction",
                                "RelationshipSatisfaction", "WorkLifeBalance"]].mean(axis=1)
    d["TenureRatio"] = d["YearsAtCompany"] / (d["TotalWorkingYears"] + 1)
    d["PromoGapRatio"] = d["YearsSinceLastPromotion"] / (d["YearsAtCompany"] + 1)
    d["IsNewEmployee"] = (d["YearsAtCompany"] <= 1).astype(int)
    d["YoungSingle"] = ((d["Age"] < 30) & (d["MaritalStatus"] == "Single")).astype(int)
    d["OverTimeJuniorLevel"] = d["OverTime"] * (d["JobLevel"] == 1).astype(int)
    d["NoStockOptions"] = (d["StockOptionLevel"] == 0).astype(int)
    return d
