import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# --- Page Configuration ---
st.set_page_config(
    page_title="Obesity Risk Predictor",
    page_icon="⚖️",
    layout="wide"
)


# --- Caching Functions for Performance ---
# Cache data loading
@st.cache_data
def load_data(url):
    """Load data from the specified URL and return a DataFrame."""
    df = pd.read_csv(url)
    return df


# Cache model training
@st.cache_resource
def train_models(df):
    """Preprocess data and train OvA and OvO models."""
    # --- 1. Preprocessing ---
    # Standardize numerical features
    continuous_columns = df.select_dtypes(include=['float64']).columns.tolist()
    scaler = StandardScaler()
    df[continuous_columns] = scaler.fit_transform(df[continuous_columns])

    # One-hot encode categorical features
    categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
    categorical_columns.remove('NObeyesdad')
    encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
    encoded_features = encoder.fit_transform(df[categorical_columns])
    encoded_df = pd.DataFrame(encoded_features, columns=encoder.get_feature_names_out(categorical_columns))

    # Combine processed features
    prepped_data = pd.concat([df.drop(columns=categorical_columns), encoded_df], axis=1)

    # Encode the target variable and store the mapping
    target_mapping = {code: category for code, category in
                      enumerate(df['NObeyesdad'].astype('category').cat.categories)}
    prepped_data['NObeyesdad'] = prepped_data['NObeyesdad'].astype('category').cat.codes

    # --- 2. Model Training ---
    X = prepped_data.drop('NObeyesdad', axis=1)
    y = prepped_data['NObeyesdad']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train One-vs-All (OvA) model
    model_ova = OneVsRestClassifier(LogisticRegression(max_iter=1000))
    model_ova.fit(X_train, y_train)
    y_pred_ova = model_ova.predict(X_test)
    acc_ova = accuracy_score(y_test, y_pred_ova)

    # Train One-vs-One (OvO) model
    model_ovo = OneVsOneClassifier(LogisticRegression(max_iter=1000))
    model_ovo.fit(X_train, y_train)
    y_pred_ovo = model_ovo.predict(X_test)
    acc_ovo = accuracy_score(y_test, y_pred_ovo)

    # Return trained objects
    return {
        "model_ova": model_ova,
        "model_ovo": model_ovo,
        "scaler": scaler,
        "encoder": encoder,
        "accuracy_ova": acc_ova,
        "accuracy_ovo": acc_ovo,
        "target_mapping": target_mapping,
        "X_columns": X.columns,
        "continuous_columns": continuous_columns,
        "categorical_columns": categorical_columns
    }


# --- Main Application ---
st.title("⚖️ Obesity Risk Prediction")
st.write(
    "This interactive web app predicts obesity risk based on lifestyle and physical condition data. The prediction is made using a One-vs-One classification model.")

# Load data and train models
file_path = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/GkDzb7bWrtvGXdPOfk6CIg/Obesity-level-prediction-dataset.csv"
raw_df = load_data(file_path)
trained_objects = train_models(raw_df.copy())  # Use a copy to keep raw_df unchanged

# Extract trained components
model_ovo = trained_objects["model_ovo"]
scaler = trained_objects["scaler"]
encoder = trained_objects["encoder"]
target_mapping = trained_objects["target_mapping"]

# --- Sidebar for User Input ---
st.sidebar.header("Enter Your Information")


def user_input_features():
    """Create sidebar inputs and return a DataFrame of user inputs."""
    gender = st.sidebar.selectbox("Gender", ("Male", "Female"))
    age = st.sidebar.slider("Age", 14, 61, 25)
    height = st.sidebar.slider("Height (m)", 1.45, 1.98, 1.70)
    weight = st.sidebar.slider("Weight (kg)", 39.0, 173.0, 70.0)
    family_history = st.sidebar.selectbox("Family History with Overweight", ("yes", "no"))
    favc = st.sidebar.selectbox("Frequent Consumption of High Caloric Food (FAVC)", ("yes", "no"))
    fcvc = st.sidebar.slider("Frequency of Consumption of Vegetables (FCVC)", 1, 3, 2)
    ncp = st.sidebar.slider("Number of Main Meals (NCP)", 1, 4, 3)
    caec = st.sidebar.selectbox("Consumption of Food Between Meals (CAEC)", ("no", "Sometimes", "Frequently", "Always"))
    smoke = st.sidebar.selectbox("Do you smoke?", ("yes", "no"))
    ch2o = st.sidebar.slider("Daily Water Consumption (Liters)", 1.0, 3.0, 2.0)
    scc = st.sidebar.selectbox("Calories Consumption Monitoring (SCC)", ("yes", "no"))
    faf = st.sidebar.slider("Physical Activity Frequency (days/week)", 0, 3, 1)
    tue = st.sidebar.slider("Time Using Technology Devices (hours/day)", 0, 2, 1)
    calc = st.sidebar.selectbox("Alcohol Consumption (CALC)", ("no", "Sometimes", "Frequently", "Always"))
    mtrans = st.sidebar.selectbox("Transportation Used",
                                  ('Public_Transportation', 'Automobile', 'Walking', 'Motorbike', 'Bike'))

    data = {
        'Gender': gender, 'Age': float(age), 'Height': float(height), 'Weight': float(weight),
        'family_history_with_overweight': family_history, 'FAVC': favc, 'FCVC': float(fcvc),
        'NCP': float(ncp), 'CAEC': caec, 'SMOKE': smoke, 'CH2O': float(ch2o),
        'SCC': scc, 'FAF': float(faf), 'TUE': float(tue), 'CALC': calc, 'MTRANS': mtrans
    }
    features = pd.DataFrame(data, index=[0])
    return features


input_df = user_input_features()

# --- Prediction Logic ---
st.header("Prediction")
st.write("Based on your inputs, the model predicts your obesity risk is:")

# Preprocess the user input
input_df_processed = input_df.copy()

# Scale continuous features
input_df_processed[trained_objects["continuous_columns"]] = scaler.transform(
    input_df_processed[trained_objects["continuous_columns"]])

# One-hot encode categorical features
encoded_input = encoder.transform(input_df_processed[trained_objects["categorical_columns"]])
encoded_input_df = pd.DataFrame(encoded_input,
                                columns=encoder.get_feature_names_out(trained_objects["categorical_columns"]))

# Combine into a single dataframe for prediction
final_input_df = pd.concat([
    input_df_processed.drop(columns=trained_objects["categorical_columns"]),
    encoded_input_df
], axis=1)

# Ensure the column order matches the training data
final_input_df = final_input_df[trained_objects['X_columns']]

# Make prediction
prediction_code = model_ovo.predict(final_input_df)[0]
prediction_label = target_mapping[prediction_code]

# Display the result
st.success(f"**{prediction_label.replace('_', ' ')}**")

# --- Prediction Probabilities ---
st.subheader("Prediction Probabilities")
st.write("This chart shows the model's confidence for each possible category.")

# Get decision function scores (proxy for probabilities in OvO)
# Note: OvO doesn't have a direct `predict_proba`. We use decision_function to show confidence.
decision_scores = model_ovo.decision_function(final_input_df)[0]


# We can normalize these scores to be more like probabilities for visualization
# This is a simple softmax-like normalization for display purposes
def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)


probabilities = softmax(decision_scores)
prob_df = pd.DataFrame({
    'Category': [target_mapping[i].replace('_', ' ') for i in range(len(target_mapping))],
    'Probability': probabilities
}).sort_values(by='Probability', ascending=False)

fig, ax = plt.subplots()
sns.barplot(x='Probability', y='Category', data=prob_df, palette='viridis', ax=ax)
ax.set_xlabel("Probability")
ax.set_ylabel("Obesity Risk Category")
st.pyplot(fig)

# --- Model Performance Section ---
with st.expander("View Model Performance & Data"):
    st.subheader("Model Accuracy")
    col1, col2 = st.columns(2)
    col1.metric("One-vs-All (OvA) Accuracy", f"{trained_objects['accuracy_ova']:.2%}")
    col2.metric("One-vs-One (OvO) Accuracy", f"{trained_objects['accuracy_ovo']:.2%}")
    st.write("The One-vs-One model was chosen for predictions due to its higher accuracy on the test set.")

    st.subheader("Raw Dataset")
    st.write(raw_df.head())

    st.subheader("Class Distribution")
    fig_dist, ax_dist = plt.subplots()
    sns.countplot(y='NObeyesdad', data=raw_df, ax=ax_dist)
    ax_dist.set_title('Distribution of Obesity Levels')
    st.pyplot(fig_dist)