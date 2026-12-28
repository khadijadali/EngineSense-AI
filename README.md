# EngineSense AI
### Deep Learning-Based Predictive Maintenance & Anomaly Detection

## Overview

EngineSense AI is a predictive maintenance project that uses Deep Learning techniques to detect abnormal behavior in industrial equipment through multivariate time-series sensor data.

The project is based on the NASA C-MAPSS turbofan engine degradation dataset.

## Objectives

- Analyze industrial sensor data.
- Learn normal equipment operating patterns.
- Detect anomalies using reconstruction errors.
- Compare different Deep Learning architectures.
- Develop an interactive Streamlit dashboard.

## Dataset

**NASA C-MAPSS – FD001**

The dataset contains turbofan engine operating cycles, operational settings, and sensor measurements.

Source: [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

## Deep Learning Models

Four architectures are investigated:

1. LSTM Autoencoder
2. Denoising LSTM Autoencoder
3. LSTM Variational Autoencoder (VAE)
4. Wasserstein GAN with Gradient Penalty (WGAN-GP)

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit

## Evaluation Metrics

- AUROC
- Precision
- Recall
- F1-score

## Application

An interactive Streamlit dashboard allows users to upload sensor data, select an engine, and visualize anomaly detection results.

## Project Structure

```text
EngineSense-AI/
├── app/
├── notebooks/
├── models/
├── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## Project Status

In Progress.

## Author

**Khadija Dali**  
Data Science & Artificial Intelligence Engineering Student  
TEK-UP University
