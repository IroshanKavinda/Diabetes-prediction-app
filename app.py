import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, roc_auc_score
import joblib  # To save/load the model
import os

# Page Config
st.set_page_config(
    page_title="Diabetes Prediction App",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("🩺 Diabetes Prediction with KNN")

# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv("D:/year 3 sem 2/iroshan pro/product/diabetes.csv")
    df_copy = df.copy(deep=True)
    # Replace 0 with NaN for key columns
    cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df_copy[cols] = df_copy[cols].replace(0, np.nan)
    # Fill missing values
    df_copy['Glucose'].fillna(df_copy['Glucose'].mean(), inplace=True)
    df_copy['BloodPressure'].fillna(df_copy['BloodPressure'].mean(), inplace=True)
    df_copy['SkinThickness'].fillna(df_copy['SkinThickness'].median(), inplace=True)
    df_copy['Insulin'].fillna(df_copy['Insulin'].median(), inplace=True)
    df_copy['BMI'].fillna(df_copy['BMI'].median(), inplace=True)
    return df_copy

# Train Model (cached for performance)
@st.cache_resource
def train_model():
    df = load_data()
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    # Train KNN (k=11 from your analysis)
    knn = KNeighborsClassifier(n_neighbors=11)
    knn.fit(X_train, y_train)
    return knn, scaler, X_test, y_test

# Load data and model
df = load_data()
knn, scaler, X_test, y_test = train_model()

# Sidebar for user input
st.sidebar.header("Patient Details")
def user_input():
    pregnancies = st.sidebar.slider('Pregnancies', 0, 17, 3)
    glucose = st.sidebar.slider('Glucose', 0, 200, 117)
    bp = st.sidebar.slider('Blood Pressure (mm Hg)', 0, 122, 72)
    skin_thickness = st.sidebar.slider('Skin Thickness (mm)', 0, 99, 23)
    insulin = st.sidebar.slider('Insulin (mu U/ml)', 0, 846, 30)
    bmi = st.sidebar.slider('BMI', 0.0, 67.1, 32.0)
    dpf = st.sidebar.slider('Diabetes Pedigree Function', 0.078, 2.42, 0.3725)
    age = st.sidebar.slider('Age', 21, 81, 29)
    return {
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': bp,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age': age
    }

# Get input
user_data = user_input()
input_df = pd.DataFrame(user_data, index=[0])

# Display user input
st.subheader("Patient Input")
st.write(input_df)

# Predict
input_scaled = scaler.transform(input_df)
prediction = knn.predict(input_scaled)
pred_prob = knn.predict_proba(input_scaled)

# Show results
st.subheader("Prediction")
outcome = "Diabetic" if prediction[0] == 1 else "Not Diabetic"
col1, col2 = st.columns(2)
with col1:
    st.metric("Prediction", outcome)
with col2:
    st.metric("Probability", f"{pred_prob[0][1]*100:.2f}%")

# Model Evaluation
st.subheader("Model Performance")

# Confusion Matrix
st.markdown("**Confusion Matrix**")
y_pred = knn.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
st.pyplot(fig)

# Metrics
st.markdown("**Classification Report**")
report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose()
st.dataframe(report_df)

# ROC Curve
st.markdown("**ROC Curve**")
fpr, tpr, _ = roc_curve(y_test, knn.predict_proba(X_test)[:, 1])
fig2, ax2 = plt.subplots()
ax2.plot(fpr, tpr, label=f'AUC = {roc_auc_score(y_test, y_pred):.2f}')
ax2.plot([0, 1], [0, 1], 'k--')
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.legend()
st.pyplot(fig2)

# Data Exploration
if st.checkbox("Show Data Exploration"):
    st.subheader("Data Analysis")
    
    # Histograms
    st.markdown("**Feature Distributions**")
    fig3, axes = plt.subplots(4, 2, figsize=(15, 15))
    for i, col in enumerate(df.columns[:-1]):
        sns.histplot(df[col], ax=axes[i//2, i%2], kde=True)
    plt.tight_layout()
    st.pyplot(fig3)
    
    # Correlation
    st.markdown("**Correlation Matrix**")
    fig4, ax4 = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax4)
    st.pyplot(fig4)