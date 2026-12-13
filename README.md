# Mental Disorder Classification | Applied and Explainable Machine Learning
Paper Link: https://dl.acm.org/doi/10.1145/3793449.3793453

## Overview
This project applies supervised learning to classify mental disorders based on a range of behavioral indicators. By combining multiple machine learning models, the system aims to assist early-stage mental health diagnosis. This was further extended by SHAP explanability (XML), details of which can be found in our pubished paper. 


## Dataset
- Source: Kaggle  
- Patient records with features including sleep issues, self-harm tendencies, anxiety, emotional stability, etc.

## Models Applied
- CatBoost Classifier (83% Accuracy)
- Voting Ensemble (Random Forest, KNN, Decision Tree)
- XGBoost, LightGBM, AdaBoost
- Neural Network (Keras)

## Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrices
- Model comparison via heatmaps and correlation plots

## Tools & Libraries
- Scikit-learn, TensorFlow Keras  
- CatBoost, LightGBM, XGBoost  
- Pandas, Seaborn, Matplotlib

## Outcome
A reliable, interpretable model capable of aiding professionals in recognizing mental health patterns. The ensemble models showed strong performance across all major evaluation metrics.
