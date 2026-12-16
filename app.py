import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score
)

st.set_page_config(page_title="ML Score Prediction", page_icon="🎓", layout="wide")

st.title("🎓 ML Score Prediction Website")
st.write("Predict future academic SCORES using Machine Learning.")
st.write("To enter name and view the round 1 and round 2 scores- click on the top left icon one your mobile screen")

# Generate clearly labelled synthetic training data
np.random.seed(42)
n = 1000
ability = np.random.normal(70, 12, n)

data = pd.DataFrame({
    f"Round_{i}": np.clip(ability + np.random.normal(0, 8, n), 0, 100)
    for i in range(1, 6)
})

data["Final_Average"] = data[
    ["Round_1", "Round_2", "Round_3", "Round_4", "Round_5"]
].mean(axis=1)

data["Performance"] = pd.cut(
    data["Final_Average"],
    bins=[-1, 60, 80, 101],
    labels=["Low", "Average", "High"]
)

X = data[["Round_1", "Round_2"]]
y = data[["Round_3", "Round_4", "Round_5"]]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Regression models
reg_models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, max_depth=6, random_state=42
    )
}

reg_results = []

for name, model in reg_models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    reg_results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, pred),
        "MSE": mean_squared_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2 Score": r2_score(y_test, pred)
    })

reg_results = pd.DataFrame(reg_results)

# Classification models
Xc = data[["Round_1", "Round_2"]]
yc = data["Performance"]

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    Xc, yc, test_size=0.2, random_state=42, stratify=yc
)

class_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42)
}

class_results = []

for name, model in class_models.items():
    model.fit(Xc_train, yc_train)
    pred = model.predict(Xc_test)

    class_results.append({
        "Model": name,
        "Accuracy": accuracy_score(yc_test, pred),
        "Precision": precision_score(yc_test, pred, average="weighted", zero_division=0),
        "Recall": recall_score(yc_test, pred, average="weighted", zero_division=0),
        "F1 Score": f1_score(yc_test, pred, average="weighted", zero_division=0)
    })

class_results = pd.DataFrame(class_results)

# Student inputs
st.sidebar.header("Student Details")

student_name = st.sidebar.text_input("Student Name", "Your Name")
r1 = st.sidebar.number_input("Round 1 Score", 0.0, 100.0, 70.0)
r2 = st.sidebar.number_input("Round 2 Score", 0.0, 100.0, 75.0)

student_data = pd.DataFrame({
    "Round_1": [r1],
    "Round_2": [r2]
})

# Best regression and classification models
best_reg_name = reg_results.loc[reg_results["RMSE"].idxmin(), "Model"]
best_reg = reg_models[best_reg_name]

best_class_name = class_results.loc[class_results["F1 Score"].idxmax(), "Model"]
best_class = class_models[best_class_name]

predictions = np.clip(best_reg.predict(student_data)[0], 0, 100)
final_average = np.mean([r1, r2, *predictions])
category = best_class.predict(student_data)[0]

st.header(f"Welcome, {student_name}!")

col1, col2, col3 = st.columns(3)

col1.metric("Current Average", f"{(r1+r2)/2:.2f}")
col2.metric("Predicted Final Average", f"{final_average:.2f}")
col3.metric("Predicted Category", str(category))

st.subheader("📊 Predicted Round Scores")

score_df = pd.DataFrame({
    "Round": ["Round 1", "Round 2", "Round 3", "Round 4", "Round 5"],
    "Score": [r1, r2, *predictions]
})

st.dataframe(score_df, use_container_width=True)

fig, ax = plt.subplots()
ax.plot(score_df["Round"], score_df["Score"], marker="o")
ax.set_ylim(0, 100)
ax.set_ylabel("Score")
ax.set_title("Actual and Predicted Round Scores")
st.pyplot(fig)

st.subheader("🤖 Regression Model Comparison")
st.dataframe(reg_results, use_container_width=True)

st.write("Best Regression Model:", best_reg_name)

st.subheader("📈 Classification Model Comparison")
st.dataframe(class_results, use_container_width=True)

st.write("Best Classification Model:", best_class_name)

# Personal Round 3 prediction comparison
st.subheader("🎯 Your Own Round 3 Prediction")

own_prediction = st.number_input(
    "Enter your own predicted Round 3 score",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

st.write(f"Your prediction: **{own_prediction:.2f}**")
st.write(f"ML model prediction: **{predictions[0]:.2f}**")


# What-if simulator
st.header("🧪 What-If Simulator")

sim_r1 = st.slider("Change Round 1 Score", 0, 100, int(r1))
sim_r2 = st.slider("Change Round 2 Score", 0, 100, int(r2))

sim_data = pd.DataFrame({
    "Round_1": [sim_r1],
    "Round_2": [sim_r2]
})

sim_predictions = np.clip(best_reg.predict(sim_data)[0], 0, 100)
sim_average = np.mean([sim_r1, sim_r2, *sim_predictions])

st.metric("Simulated Final Average", f"{sim_average:.2f}")

st.info(
    "Note: The training dataset is synthetic and generated for demonstration. "
    "Predictions and evaluation metrics are not verified against real student results. "
    "Model performance on synthetic data does not guarantee real world accuracy."
)

import plotly.graph_objects as go

st.header("Performance Overview")

gauge = go.Figure(go.Indicator(
    mode="gauge+number",
    value=float(final_average),
    title={"text": "Predicted Final Average"},
    gauge={
        "axis": {"range": [0, 100]},
        "bar": {"color": "#2563EB"},
        "steps": [
            {"range": [0, 60], "color": "#FECACA"},
            {"range": [60, 80], "color": "#FEF3C7"},
            {"range": [80, 100], "color": "#BBF7D0"}
        ]
    }
))

st.plotly_chart(gauge, use_container_width=True)

if final_average >= 80:
    st.success("Excellent! Your predicted performance is HIGH.")
elif final_average >= 60:
    st.warning("Your predicted performance is AVERAGE.")
else:
    st.error("Your predicted performance is LOW.")

st.markdown("""
<style>

/* Main website background */
.stApp {
    background: linear-gradient(
        135deg,
        #E0F2FE,
        #EEF2FF,
        #FCE7F3
    );
}

/* Sidebar background */
[data-testid="stSidebar"] {
    background-color: #DBEAFE;
}

/* Main headings */
h1, h2, h3 {
    color: #1E3A8A;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 3px 10px rgba(0,0,0,0.08);
}

/* Buttons */
.stButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

st.markdown("---")

st.header("🎓 What I Learned Through This Project")

st.write(
    "Building this ML Score Prediction project helped me understand "
    "how Machine Learning works in a practical environment, from "
    "creating a dataset to training models and deploying a web application."
)

# Learning journey cards

col1, col2, col3 = st.columns(3)

with col1:
    st.info("""
    **1. Data Generation**

    Understood how datasets are structured and how features and target
    variables are used in Machine Learning.
    """)

with col2:
    st.info("""
    **2. Model Training**

    Learned how to train different ML algorithms and use them to
    predict future scores.
    """)

with col3:
    st.info("""
    **3. Model Evaluation**

    Understood how evaluation metrics help us compare models and
    measure their performance.
    """)

col4, col5, col6 = st.columns(3)

with col4:
    st.success("""
    **4. Regression**

    Learned to predict continuous numerical values such as future
    examination scores.
    """)

with col5:
    st.success("""
    **5. Classification**

    Learned to classify predicted performance into High, Average
    and Low categories.
    """)

with col6:
    st.success("""
    **6. Deployment**

    Learned how to build a Streamlit application and deploy it
    using Streamlit Community Cloud.
    """)



import plotly.express as px

st.markdown("---")
st.header("🏆 Few ML Model Performance Comparison Grapghs:")

st.subheader("Regression Model Evaluation")

regression_metrics = reg_results.melt(
    id_vars=["Model"],
    value_vars=["MAE", "MSE", "RMSE"],
    var_name="Metric",
    value_name="Score"
)

fig1 = px.bar(
    regression_metrics,
    x="Model",
    y="Score",
    color="Metric",
    barmode="group",
    text_auto=".2f",
    title="Regression Models: Error Comparison"
)

fig1.update_layout(
    template="plotly_white",
    xaxis_title="Regression Models",
    yaxis_title="Error Value",
    legend_title="Evaluation Metrics"
)

st.plotly_chart(fig1, use_container_width=True)


st.subheader("R² Score Comparison")

fig2 = px.bar(
    reg_results,
    x="Model",
    y="R2 Score",
    color="Model",
    text_auto=".3f",
    title="R² Score of Regression Models"
)

fig2.update_layout(
    template="plotly_white",
    xaxis_title="Models",
    yaxis_title="R² Score"
)

st.plotly_chart(fig2, use_container_width=True)


st.markdown("---")
st.subheader("Best Performing Models")

best_regression = reg_results.loc[
    reg_results["RMSE"].idxmin()
]

best_classification = class_results.loc[
    class_results["F1 Score"].idxmax()
]

col1, col2 = st.columns(2)

with col1:
    st.success("Best Regression Model")

    st.metric(
        "Algorithm",
        best_regression["Model"]
    )

    st.metric(
        "RMSE",
        round(best_regression["RMSE"], 3)
    )

with col2:
    st.success("Best Classification Model")

    st.metric(
        "Algorithm",
        best_classification["Model"]
    )

    st.metric(
        "F1 Score",
        round(best_classification["F1 Score"], 3)
    )
