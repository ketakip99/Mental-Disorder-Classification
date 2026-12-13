# Mental Disorder Classification | Applied and Explainable Machine Learning
Paper Link: https://dl.acm.org/doi/10.1145/3793449.3793453

## Overview
This project focuses on classifying mental disorders using behavioral and psychological indicators. By combining multiple machine learning models, the system aims to assist early-stage mental health diagnosis. It explores traditional ML algorithms, ensemble learning, attention-based neural networks, and Explainable AI (SHAP).

## Dataset
[Mental Disorder Classification – Kaggle](https://www.kaggle.com/datasets/cid007/mental-disorder-classification)

- Patient records with 18 attributes
- 4 target classes: Bipolar Type-1, Bipolar Type-2, Depression, and Normal.

## Models Implemented

- **Machine Learning:** CatBoost, XGBoost, LightGBM, AdaBoost, SVM, KNN, Decision Tree, Random Forest.
- **Ensemble Learning:** Hard Voting, Soft Voting, Stacking.
- **Naive Bayes:** Gaussian and Bernoulli.
- **Deep Learning:** Feed-forward Neural Network and Attention-Based Neural Networks.

## Explainable AI & Evaluation

- SHAP feature importance and summary plots.
- Confusion matrix.
- Correlation heatmap.
- Classification reports (Precision, Recall, F1-score).
- Random Forest hyperparameter tuning using GridSearchCV.
- Training and validation performance visualizations.

## Tools & Libraries
- Scikit-learn, TensorFlow Keras  
- CatBoost, LightGBM, XGBoost  
- Pandas, Seaborn, Matplotlib

## Outcome
A reliable, interpretable model capable of aiding professionals in recognizing mental health patterns. The ensemble models showed strong performance across all major evaluation metrics.

## Disclaimer

This project is for academic and educational purposes only. Its predictions are experimental and are not intended for clinical diagnosis.

## Contributors

- Ketaki Paranjape
- Rajasi Barapatre
