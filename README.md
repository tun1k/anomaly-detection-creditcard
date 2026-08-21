# Anomaly Detection in Credit Card Transactions Using Autoencoders

This project explores an autoencoder-based approach for detecting anomalous credit card transactions and identifying potential fraud patterns.

## Project Overview
- The notebook explores fraud detection using a deep autoencoder.
- Reconstruction error is used as the anomaly score.
- The model is trained on normal transactions and evaluated on mixed transaction data.
- Results are visualized using confusion matrices and ROC curves.

## Dataset
The dataset used in this project is the Credit Card Fraud Detection dataset from Kaggle. It contains anonymized credit card transaction data labeled as fraud or non-fraud. The transactions were made by European cardholders in September 2013 and include 284,807 transactions, of which 492 are fraud cases. The dataset has 31 columns, including anonymized features V1 to V28, the Time feature, the Amount feature, and the Class label.

Dataset link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Files
- `anomaly detection with AE.ipynb` - main exploratory notebook
- `requirements.txt` - Python dependencies

## Notes
- The dataset is intentionally not included in this repository because it is usually large and may require a separate download.
