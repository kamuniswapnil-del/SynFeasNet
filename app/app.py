import streamlit as st
import pandas as pd
from PIL import Image
import os

# ============================
# SAFE IMPORT (backend)
# ============================

try:
    from inference.predict import predict   # must return (prob, label)
except:
    predict = None


# ============================
# PAGE CONFIG
# ============================

st.set_page_config(
    page_title="SynFeasNet",
    layout="centered"
)

# ============================
# STYLE
# ============================

st.markdown("""
    <style>
    h1 { text-align: center; color: #2c3e50; }
    .stButton>button {
        background-color: #2c3e50;
        color: white;
        border-radius: 8px;
        height: 3em;
        width: 100%;
    }
    .result-box {
        padding: 15px;
        border-radius: 10px;
        background-color: #f5f7fa;
        border: 1px solid #e0e0e0;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# ============================
# TITLE
# ============================

st.title("🧪 SynFeasNet")
st.markdown("### Synthetic Feasibility Prediction System")

# ============================
# MODE SELECTION
# ============================

mode = st.radio("Select Mode", ["Single Prediction", "Batch Prediction"])

# ============================
# SMILES VALIDATION
# ============================

def is_valid_smiles(smiles):
    try:
        from rdkit import Chem
        return Chem.MolFromSmiles(smiles) is not None
    except:
        return True  # fallback if RDKit not available


# ============================
# SINGLE PREDICTION
# ============================

if mode == "Single Prediction":

    st.markdown("#### Enter SMILES string")

    smiles = st.text_input(
        "",
        placeholder="e.g., CCO or CC1NC(=O)..."
    )

    if st.button("Predict"):

        if smiles.strip() == "":
            st.warning("Please enter a SMILES string")

        elif not is_valid_smiles(smiles):
            st.error("Invalid SMILES string")

        elif predict is None:
            st.error("Backend not connected. Check predict() import.")

        else:
            try:
                with st.spinner("Running prediction..."):
                    prob, label = predict(smiles)

                st.markdown(f"""
                <div class="result-box">
                <b>Prediction:</b> {label} <br><br>
                <b>Confidence:</b> {prob:.4f}
                </div>
                """, unsafe_allow_html=True)

                st.progress(float(prob))

            except Exception as e:
                st.error(f"Prediction failed: {e}")


# ============================
# BATCH PREDICTION (CSV)
# ============================

elif mode == "Batch Prediction":

    st.markdown("#### Upload CSV file (must contain 'smiles' column)")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            st.write("Preview:")
            st.dataframe(df.head())

            if "smiles" not in df.columns:
                st.error("CSV must contain a 'smiles' column")

            else:
                if st.button("Run Batch Prediction"):

                    if predict is None:
                        st.error("Backend not connected.")
                    else:
                        try:
                            with st.spinner("Processing molecules..."):

                                probs = []
                                labels = []

                                for smi in df["smiles"]:
                                    try:
                                        p, l = predict(smi)
                                    except:
                                        p, l = None, "Error"

                                    probs.append(p)
                                    labels.append(l)

                                df["prediction"] = labels
                                df["confidence"] = probs

                            st.success("Batch prediction complete!")

                            st.dataframe(df.head())

                            # Download button
                            csv = df.to_csv(index=False).encode("utf-8")

                            st.download_button(
                                "Download Results CSV",
                                data=csv,
                                file_name="synfeasnet_results.csv",
                                mime="text/csv"
                            )

                        except Exception as e:
                            st.error(f"Batch failed: {e}")

        except Exception as e:
            st.error(f"Invalid file: {e}")


# ============================
# VISUALIZATION SECTION
# ============================

st.markdown("---")
st.markdown("### Model Performance")

cm_path = "checkpoints/confusion_hybrid.png"
curve_path = "checkpoints/curves_hybrid.png"

if os.path.exists(cm_path):
    st.markdown("#### Confusion Matrix")
    st.image(Image.open(cm_path), use_column_width=True)

if os.path.exists(curve_path):
    st.markdown("#### Training Curve")
    st.image(Image.open(curve_path), use_column_width=True)
