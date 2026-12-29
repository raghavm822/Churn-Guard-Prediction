# 🛡️ ChurnGuard AI

### Machine Learning Powered Customer Churn Prediction System

ChurnGuard AI is an end-to-end machine learning application designed to predict whether a telecom customer is likely to discontinue the company's services.

## Live Application

https://churnanalyzers.streamlit.app/

## Project Objective

Identify customers at risk of leaving a telecom company using demographic information, service usage, contract details and billing information.

## Machine Learning Workflow

- Data Understanding and Cleaning
- Exploratory Data Analysis (EDA)
- Statistical Analysis
- Feature Engineering
- One-Hot Encoding
- Feature Scaling
- Model Training and Comparison
- Cross-Validation
- Ensemble Learning
- Model Evaluation and Selection
- Model Serialization
- Streamlit Application Development
- Cloud Deployment

## Machine Learning Algorithms Explored

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Support Vector Machine
- Gaussian Naive Bayes
- Gradient Boosting
- XGBoost
- Voting Classifier
- Stacking Classifier

## Final Model

Gaussian Naive Bayes was selected based on the model comparison performed during development.

The deployed model uses 50 input features to predict customer churn.

## Technology Stack

Python | Pandas | NumPy | Matplotlib | Seaborn | Scikit-learn | XGBoost | Streamlit | Pickle | Git | GitHub

## Run Locally

```bash
git clone https://github.com/raghavm822/Churn-Guard-Prediction.git
cd Churn-Guard-Prediction
pip install -r requirements.txt
python -m streamlit run app.py
```

## Limitations

Predictions are machine learning estimates. Churn scores are not guaranteed or independently calibrated probabilities.

## Developer

Raghav Maheshwari

GitHub: https://github.com/raghavm822
