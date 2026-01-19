import gradio as gr
import numpy as np
import joblib

# Load saved model (you will upload model.pkl too)
model = joblib.load("model.pkl")

def predict_diabetes(pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age):
    x = np.array([pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]).reshape(1, -1)

    pred = model.predict(x)[0]
    prob = model.predict_proba(x)[0][1]

    label = "Diabetic" if pred == 1 else "Not Diabetic"
    return label, float(prob)

demo = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="Pregnancies"),
        gr.Number(label="Glucose"),
        gr.Number(label="BloodPressure"),
        gr.Number(label="SkinThickness"),
        gr.Number(label="Insulin"),
        gr.Number(label="BMI"),
        gr.Number(label="DiabetesPedigreeFunction"),
        gr.Number(label="Age"),
    ],
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Number(label="Probability (Diabetic)")
    ],
    title="Diabetes Prediction System",
    description="Enter patient details to predict diabetes."
)

demo.launch()
