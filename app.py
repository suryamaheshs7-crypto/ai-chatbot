import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
import gradio as gr

# -----------------------------
# Configuration
# -----------------------------
MODEL_PATH = "model.pkl"
CSV_PATH = "health_chatbot_structured_features.csv"

TEXT_FEATURE = 'symptoms_text'
NUM_FEATURE = 'duration_days_reported'
CAT_FEATURE = 'severity_level'
TARGET = 'disease_label'

# -----------------------------
# Train model if not exists
# -----------------------------
if not os.path.exists(MODEL_PATH):
    print("model.pkl not found. Training a new RandomForest model...")
    df = pd.read_csv(CSV_PATH)

    # Check required columns
    required_cols = [TEXT_FEATURE, NUM_FEATURE, CAT_FEATURE, TARGET]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"The following required columns are missing in the CSV: {missing_cols}")

    # Convert numeric column to proper type
    df[NUM_FEATURE] = pd.to_numeric(df[NUM_FEATURE], errors='coerce')
    df = df.dropna(subset=[NUM_FEATURE, TARGET, CAT_FEATURE])  # drop rows with missing values

    # Preprocessing pipeline with unknown category handling
    preprocessor = ColumnTransformer(
        transformers=[
            ('text', TfidfVectorizer(), TEXT_FEATURE),
            ('cat', OneHotEncoder(handle_unknown='ignore'), [CAT_FEATURE]),  # <-- fix unknown categories
        ],
        remainder='passthrough'  # keep numeric as-is
    )

    # Pipeline with classifier
    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    # Training
    X = df[[TEXT_FEATURE, CAT_FEATURE, NUM_FEATURE]]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model_pipeline.fit(X_train, y_train)
    joblib.dump(model_pipeline, MODEL_PATH)
    print("New model trained and saved as model.pkl")
else:
    print("Loading existing model.pkl...")
    model_pipeline = joblib.load(MODEL_PATH)

# -----------------------------
# Prediction function
# -----------------------------
def predict_target(symptoms_text, duration_days_reported, severity_level):
    try:
        # Ensure numeric input is float
        duration_days_reported = float(duration_days_reported)
        input_df = pd.DataFrame([[symptoms_text, severity_level, duration_days_reported]],
                                columns=[TEXT_FEATURE, CAT_FEATURE, NUM_FEATURE])
        prediction = model_pipeline.predict(input_df)[0]
        return prediction
    except Exception as e:
        return f"Error: {e}"

# -----------------------------
# Gradio Interface
# -----------------------------
gr.Interface(
    fn=predict_target,
    inputs=[
        gr.Textbox(label=TEXT_FEATURE),
        gr.Number(label=NUM_FEATURE),
        gr.Dropdown(choices=['mild', 'moderate', 'severe'], label=CAT_FEATURE)
    ],
    outputs=gr.Textbox(label="Predicted Disease"),
    title="Health Chatbot Predictor",
    description="Enter symptoms, duration, and severity to predict the disease. Automatically trains a new model if none exists."
).launch()
