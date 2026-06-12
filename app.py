import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from model.utils import load_data
from model.train import train_model

st.set_page_config(
    page_title="ANN Breast Cancer Classification",
    layout="wide"
)

st.title(
    "🧠 Breast Cancer Classification using ANN"
)

st.sidebar.header(
    "ANN Hyperparameters"
)

hidden_neurons = st.sidebar.slider(
    "Hidden Layer Neurons",
    min_value=5,
    max_value=100,
    value=20
)

df = load_data()

st.subheader(
    "Dataset Preview"
)

st.dataframe(
    df.head()
)

X = df.drop(
    "diagnosis",
    axis=1
)

y = df["diagnosis"]

model, accuracy, predictions, y_test = train_model(
    X,
    y,
    hidden_neurons
)

st.subheader(
    "Model Accuracy"
)

st.success(
    f"{accuracy:.4f}"
)

st.subheader(
    "Prediction Distribution"
)

pred_df = pd.DataFrame(
    predictions,
    columns=["Prediction"]
)

st.bar_chart(
    pred_df["Prediction"]
    .value_counts()
)

st.subheader(
    "Confusion Matrix"
)

cm = confusion_matrix(
    y_test,
    predictions
)

fig, ax = plt.subplots(
    figsize=(6,5)
)

ax.imshow(
    cm
)

for i in range(
    len(cm)
):
    for j in range(
        len(cm[0])
    ):

        ax.text(
            j,
            i,
            cm[i, j],
            ha="center"
        )

ax.set_xlabel(
    "Predicted"
)

ax.set_ylabel(
    "Actual"
)

ax.set_title(
    "Confusion Matrix"
)

st.pyplot(fig)

st.subheader(
    "ANN Information"
)

st.write(
    f"Hidden Neurons: {hidden_neurons}"
)

st.write(
    "Input Layer → Hidden Layer → Output Layer"
)

st.write(
    "ANN learns complex non-linear patterns in data."
)