import streamlit as st
import pandas as pd
import numpy as np
import pickle

# =====================
# LOAD FILES
# =====================

model = pickle.load(open("random_forest.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))
feature_names = pickle.load(open("feature_names.pkl", "rb"))

# =====================
# PAGE CONFIG
# =====================

st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="📊",
    layout="wide"
)

st.title("🚀 AI Employee Attrition Prediction System")
st.markdown("Predict whether an employee is likely to leave the company.")

# =====================
# SIDEBAR
# =====================

st.sidebar.header("Employee Information")

# Numerical Inputs

Age = st.sidebar.slider("Age", 18, 60, 30)

DailyRate = st.sidebar.number_input(
    "Daily Rate",
    100,
    1500,
    800
)

DistanceFromHome = st.sidebar.slider(
    "Distance From Home",
    1,
    30,
    5
)

Education = st.sidebar.selectbox(
    "Education",
    [1, 2, 3, 4, 5]
)

EnvironmentSatisfaction = st.sidebar.selectbox(
    "Environment Satisfaction",
    [1, 2, 3, 4]
)

HourlyRate = st.sidebar.slider(
    "Hourly Rate",
    30,
    100,
    60
)

JobInvolvement = st.sidebar.selectbox(
    "Job Involvement",
    [1, 2, 3, 4]
)

JobLevel = st.sidebar.selectbox(
    "Job Level",
    [1, 2, 3, 4, 5]
)

JobSatisfaction = st.sidebar.selectbox(
    "Job Satisfaction",
    [1, 2, 3, 4]
)

MonthlyIncome = st.sidebar.number_input(
    "Monthly Income",
    1000,
    50000,
    5000
)

MonthlyRate = st.sidebar.number_input(
    "Monthly Rate",
    2000,
    30000,
    15000
)

NumCompaniesWorked = st.sidebar.slider(
    "Companies Worked",
    0,
    10,
    2
)

PercentSalaryHike = st.sidebar.slider(
    "Salary Hike %",
    10,
    30,
    15
)

PerformanceRating = st.sidebar.selectbox(
    "Performance Rating",
    [3, 4]
)

RelationshipSatisfaction = st.sidebar.selectbox(
    "Relationship Satisfaction",
    [1, 2, 3, 4]
)

StockOptionLevel = st.sidebar.selectbox(
    "Stock Option Level",
    [0, 1, 2, 3]
)

TotalWorkingYears = st.sidebar.slider(
    "Total Working Years",
    0,
    40,
    8
)

TrainingTimesLastYear = st.sidebar.slider(
    "Training Times Last Year",
    0,
    10,
    2
)

WorkLifeBalance = st.sidebar.selectbox(
    "Work Life Balance",
    [1, 2, 3, 4]
)

YearsAtCompany = st.sidebar.slider(
    "Years At Company",
    0,
    40,
    5
)

YearsInCurrentRole = st.sidebar.slider(
    "Years In Current Role",
    0,
    20,
    3
)

YearsSinceLastPromotion = st.sidebar.slider(
    "Years Since Last Promotion",
    0,
    15,
    1
)

YearsWithCurrManager = st.sidebar.slider(
    "Years With Current Manager",
    0,
    20,
    3
)

# =====================
# CATEGORICAL INPUTS
# =====================

BusinessTravel = st.sidebar.selectbox(
    "Business Travel",
    ['Non-Travel',
     'Travel_Frequently',
     'Travel_Rarely']
)

Department = st.sidebar.selectbox(
    "Department",
    ['Human Resources',
     'Research & Development',
     'Sales']
)

EducationField = st.sidebar.selectbox(
    "Education Field",
    ['Human Resources',
     'Life Sciences',
     'Marketing',
     'Medical',
     'Other',
     'Technical Degree']
)

Gender = st.sidebar.selectbox(
    "Gender",
    ['Female',
     'Male']
)

JobRole = st.sidebar.selectbox(
    "Job Role",
    ['Healthcare Representative',
     'Human Resources',
     'Laboratory Technician',
     'Manager',
     'Manufacturing Director',
     'Research Director',
     'Research Scientist',
     'Sales Executive',
     'Sales Representative']
)

MaritalStatus = st.sidebar.selectbox(
    "Marital Status",
    ['Divorced',
     'Married',
     'Single']
)

OverTime = st.sidebar.selectbox(
    "Over Time",
    ['No',
     'Yes']
)

# =====================
# ENCODING
# =====================

BusinessTravel = encoders["BusinessTravel"].transform([BusinessTravel])[0]
Department = encoders["Department"].transform([Department])[0]
EducationField = encoders["EducationField"].transform([EducationField])[0]
Gender = encoders["Gender"].transform([Gender])[0]
JobRole = encoders["JobRole"].transform([JobRole])[0]
MaritalStatus = encoders["MaritalStatus"].transform([MaritalStatus])[0]
OverTime = encoders["OverTime"].transform([OverTime])[0]

# =====================
# INPUT DATAFRAME
# =====================

input_df = pd.DataFrame([{
    'Age': Age,
    'BusinessTravel': BusinessTravel,
    'DailyRate': DailyRate,
    'Department': Department,
    'DistanceFromHome': DistanceFromHome,
    'Education': Education,
    'EducationField': EducationField,
    'EnvironmentSatisfaction': EnvironmentSatisfaction,
    'Gender': Gender,
    'HourlyRate': HourlyRate,
    'JobInvolvement': JobInvolvement,
    'JobLevel': JobLevel,
    'JobRole': JobRole,
    'JobSatisfaction': JobSatisfaction,
    'MaritalStatus': MaritalStatus,
    'MonthlyIncome': MonthlyIncome,
    'MonthlyRate': MonthlyRate,
    'NumCompaniesWorked': NumCompaniesWorked,
    'OverTime': OverTime,
    'PercentSalaryHike': PercentSalaryHike,
    'PerformanceRating': PerformanceRating,
    'RelationshipSatisfaction': RelationshipSatisfaction,
    'StockOptionLevel': StockOptionLevel,
    'TotalWorkingYears': TotalWorkingYears,
    'TrainingTimesLastYear': TrainingTimesLastYear,
    'WorkLifeBalance': WorkLifeBalance,
    'YearsAtCompany': YearsAtCompany,
    'YearsInCurrentRole': YearsInCurrentRole,
    'YearsSinceLastPromotion': YearsSinceLastPromotion,
    'YearsWithCurrManager': YearsWithCurrManager
}])

# Ensure correct order
input_df = input_df[feature_names]

# =====================
# PREDICTION
# =====================

if st.button("🔍 Predict Attrition"):

    scaled = scaler.transform(input_df)

    prediction = model.predict(scaled)[0]

    probability = model.predict_proba(scaled)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠ High Attrition Risk")
    else:
        st.success("✅ Employee Likely to Stay")

    st.metric(
        "Attrition Probability",
        f"{probability*100:.2f}%"
    )

    # Risk Level

    if probability > 0.70:
        st.error("🔴 HIGH RISK")

    elif probability > 0.40:
        st.warning("🟠 MEDIUM RISK")

    else:
        st.success("🟢 LOW RISK")

    # Feature Importance

    st.subheader("Top Attrition Factors")

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    st.bar_chart(
        importance_df.head(10)
        .set_index("Feature")
    )

    st.dataframe(
        importance_df.head(10),
        use_container_width=True
    )

    # HR Suggestions

    st.subheader("HR Recommendations")

    if probability > 0.70:
        st.write("""
        - Conduct retention interview
        - Review salary package
        - Improve work-life balance
        - Provide promotion opportunities
        - Increase employee engagement
        """)

    elif probability > 0.40:
        st.write("""
        - Monitor satisfaction levels
        - Schedule manager feedback sessions
        - Offer skill development programs
        """)

    else:
        st.write("""
        - Maintain engagement
        - Continue recognition programs
        - Track career progression
        """)