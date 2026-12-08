
# Titanic Survival Prediction

## Project Overview
This project predicts whether a Titanic passenger survived or not using Machine Learning classification algorithms.

The project compares two baseline models:
1. Logistic Regression
2. Random Forest Classifier

## Dataset
Titanic Dataset from Seaborn.

Source:
https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv

## Features Used
- pclass
- sex
- age
- sibsp
- parch
- fare

Target variable: survived (1 = Survived, 0 = Did Not Survive).

## Technologies Used
- Python
- Pandas
- NumPy
- Seaborn
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Methodology
1. Load the Titanic dataset.
2. Select the six required features.
3. Split the dataset into 80% training and 20% testing.
4. Handle missing numerical values using median imputation.
5. Encode categorical sex values using One-Hot Encoding.
6. Train Logistic Regression and Random Forest models.
7. Evaluate both models using accuracy, precision, recall and F1 score.
8. Display a confusion matrix for the model with the higher F1 score.

## How to Run

Install dependencies:

pip install pandas numpy seaborn matplotlib scikit-learn jupyter

Run the notebook:

jupyter notebook Titanic_Survival_Prediction.ipynb

Execute all cells from beginning to end.

## Results
The notebook displays a comparison table of both models.
The preferred model is selected based on its measured F1 score.

## Limitations
The dataset contains historical passenger information and may have missing values.
The models use only six features, so other potentially useful passenger information is excluded.

## Conclusion
This project demonstrates binary classification using two baseline Machine Learning algorithms and evaluates their performance on unseen test data.
