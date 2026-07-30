# ML Assignment 2 - Classification Models with Streamlit App

## Problem statement
Build and compare multiple classification models on a binary classification dataset, save the trained models, and deploy a Streamlit app that lets users upload a CSV file and evaluate model performance interactively.

## Dataset description
The project uses the Breast Cancer Wisconsin (Diagnostic) dataset, which is a well-known binary classification dataset with 569 samples and 30 numerical features. The target variable indicates whether the tumor is malignant or benign.

## GitHub Repository Link
Replace this placeholder with your actual GitHub repository URL after uploading the project:
https://github.com/your-username/ml-assignment-2

## Models used
The following models were trained on the same dataset and evaluated on the provided test split:

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9883 | 0.9981 | 0.9907 | 0.9907 | 0.9907 | 0.9750 |
| Decision Tree | 0.9181 | 0.9126 | 0.9346 | 0.9346 | 0.9346 | 0.8252 |
| kNN | 0.9591 | 0.9827 | 0.9386 | 1.0000 | 0.9683 | 0.9143 |
| Naive Bayes | 0.9474 | 0.9901 | 0.9375 | 0.9813 | 0.9589 | 0.8876 |
| Random Forest (Ensemble) | 0.9415 | 0.9917 | 0.9450 | 0.9626 | 0.9537 | 0.8746 |

### Observations
| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Strong baseline model with stable probabilistic outputs. |
| Decision Tree | Easy to interpret, but can overfit on small training sets. |
| kNN | Performs well when the feature space is well separated, but depends on scaling. |
| Naive Bayes | Fast and simple, often effective for linearly separable data. |
| Random Forest (Ensemble) | Often provides robust performance with reduced overfitting. |

### Overall Winner for your dataset?
Logistic Regression achieved the best overall performance on the test split for this dataset, with the highest accuracy, AUC, F1 score, and MCC.

## How to run locally
1. Install dependencies: `pip install -r requirements.txt`
2. Train the models: `python train_models.py`
3. Start the Streamlit app: `streamlit run app.py`

## Files included
- app.py
- train_models.py
- requirements.txt
- test_data.csv
- model/
- README.md
