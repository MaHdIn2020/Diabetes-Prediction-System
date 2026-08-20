import streamlit as st
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 0.75rem;
        color: white;
        text-align: center;
        margin-bottom: 0.75rem;
    }
    .metric-card h3 {
        margin: 0;
        font-size: 0.85rem;
        font-weight: 400;
        opacity: 0.85;
    }
    .metric-card p {
        margin: 0.25rem 0 0 0;
        font-size: 1.75rem;
        font-weight: 700;
    }
    .result-positive {
        background-color: #fff3f3;
        border-left: 5px solid #e74c3c;
        padding: 1.25rem 1.5rem;
        border-radius: 0.5rem;
    }
    .result-positive h2 {
        color: #c0392b;
        margin: 0 0 0.5rem 0;
    }
    .result-positive p {
        color: #555;
        margin: 0;
    }
    .result-negative {
        background-color: #f0faf0;
        border-left: 5px solid #27ae60;
        padding: 1.25rem 1.5rem;
        border-radius: 0.5rem;
    }
    .result-negative h2 {
        color: #1e8449;
        margin: 0 0 0.5rem 0;
    }
    .result-negative p {
        color: #555;
        margin: 0;
    }
    .info-box {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 0.5rem;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .info-box h4 {
        margin: 0 0 0.35rem 0;
        font-size: 0.95rem;
        color: #1a1a2e;
    }
    .info-box p {
        margin: 0;
        font-size: 0.85rem;
        color: #666;
    }
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1a1a2e;
        padding-bottom: 0.35rem;
        border-bottom: 2px solid #667eea;
        margin-bottom: 1rem;
    }
    div[data-testid="stSidebar"] {
        background-color: #fafbfc;
    }
    div[data-testid="stSidebar"] .stMarkdown h2 {
        font-size: 1.1rem;
    }
    .stButton > button {
        width: 100%;
        border-radius: 0.5rem;
        font-weight: 600;
        padding: 0.5rem 1rem;
        transition: background-color 0.2s;
    }
    div[data-testid="stForm"] {
        border: 1px solid #e0e0e0;
        border-radius: 0.75rem;
        padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model = joblib.load(os.path.join(base_dir, "diabetes.pkl"))
    scaler = joblib.load(os.path.join(base_dir, "scaler.pkl"))
    columns = joblib.load(os.path.join(base_dir, "columns.pkl"))
    return model, scaler, columns


def main():
    model, scaler, columns = load_artifacts()

    st.markdown('<p class="main-header">Diabetes Prediction System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Machine learning-based risk assessment using clinical parameters</p>',
        unsafe_allow_html=True,
    )

    col_metrics_1, col_metrics_2, col_metrics_3 = st.columns(3)
    with col_metrics_1:
        st.markdown(
            '<div class="metric-card"><h3>Algorithm</h3><p>AdaBoost</p></div>',
            unsafe_allow_html=True,
        )
    with col_metrics_2:
        st.markdown(
            '<div class="metric-card"><h3>Accuracy</h3><p>77.3%</p></div>',
            unsafe_allow_html=True,
        )
    with col_metrics_3:
        st.markdown(
            '<div class="metric-card"><h3>F1 Score</h3><p>0.690</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    with st.sidebar:
        st.markdown("## Patient Parameters")
        st.markdown("Enter the clinical measurements below.")

        with st.form("prediction_form"):
            st.markdown('<p class="section-title">Demographics</p>', unsafe_allow_html=True)
            age = st.number_input("Age", min_value=1, max_value=120, value=30, step=1)
            pregnancies = st.number_input(
                "Number of Pregnancies", min_value=0, max_value=20, value=1, step=1
            )

            st.markdown('<p class="section-title">Vital Signs</p>', unsafe_allow_html=True)
            blood_pressure = st.number_input(
                "Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70, step=1
            )

            st.markdown('<p class="section-title">Blood Work</p>', unsafe_allow_html=True)
            glucose = st.number_input(
                "Glucose Level (mg/dL)", min_value=0, max_value=300, value=120, step=1
            )
            insulin = st.number_input(
                "Insulin Level (mu U/ml)", min_value=0, max_value=1000, value=80, step=1
            )

            st.markdown('<p class="section-title">Body Measurements</p>', unsafe_allow_html=True)
            bmi = st.number_input(
                "BMI (kg/m2)", min_value=0.0, max_value=100.0, value=32.0, step=0.1, format="%.1f"
            )
            skin_thickness = st.number_input(
                "Skin Thickness (mm)", min_value=0, max_value=100, value=23, step=1
            )

            st.markdown('<p class="section-title">Hereditary Factor</p>', unsafe_allow_html=True)
            pedigree = st.number_input(
                "Diabetes Pedigree Function",
                min_value=0.0,
                max_value=5.0,
                value=0.47,
                step=0.01,
                format="%.3f",
            )

            submitted = st.form_submit_button("Run Prediction")

    if submitted:
        input_data = np.array(
            [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, pedigree, age]]
        )
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)
        probability = model.predict_proba(input_scaled)

        st.markdown("---")
        st.markdown('<p class="section-title">Prediction Result</p>', unsafe_allow_html=True)

        pred_prob = probability[0]

        if prediction[0] == 1:
            st.markdown(
                f"""
                <div class="result-positive">
                    <h2>Positive -- High Risk of Diabetes</h2>
                    <p>The model indicates a elevated likelihood of diabetes based on the provided parameters.
                    The predicted probability is <strong>{pred_prob[1]*100:.1f}%</strong>.
                    Please consult a healthcare professional for proper diagnosis and guidance.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-negative">
                    <h2>Negative -- Low Risk of Diabetes</h2>
                    <p>The model indicates a lower likelihood of diabetes based on the provided parameters.
                    The predicted probability is <strong>{pred_prob[0]*100:.1f}%</strong>.
                    Regular health checkups are still recommended.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("")
        st.markdown("### Probability Breakdown")

        prob_col1, prob_col2 = st.columns(2)
        with prob_col1:
            st.markdown(
                f"""
                <div class="info-box">
                    <h4>No Diabetes</h4>
                    <p>{pred_prob[0]*100:.1f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with prob_col2:
            st.markdown(
                f"""
                <div class="info-box">
                    <h4>Diabetes</h4>
                    <p>{pred_prob[1]*100:.1f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("")
        st.markdown("### Input Summary")
        summary_data = {
            "Parameter": [
                "Age",
                "Pregnancies",
                "Blood Pressure",
                "Glucose Level",
                "Insulin Level",
                "BMI",
                "Skin Thickness",
                "Pedigree Function",
            ],
            "Value": [
                age,
                pregnancies,
                f"{blood_pressure} mm Hg",
                f"{glucose} mg/dL",
                f"{insulin} mu U/ml",
                f"{bmi:.1f} kg/m2",
                f"{skin_thickness} mm",
                f"{pedigree:.3f}",
            ],
        }
        st.dataframe(summary_data, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown(
        '<p class="sub-header" style="text-align:center;">'
        "Built with Scikit-learn AdaBoost Classifier  |  "
        "Dataset: Pima Indians Diabetes Database  |  "
        "768 samples, 8 features"
        "</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
