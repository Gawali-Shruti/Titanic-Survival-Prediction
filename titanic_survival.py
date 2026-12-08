import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

df = sns.load_dataset('titanic')

print("Dataset loaded successfully")
print("Dataset shape:", df.shape)

df.head()

features = [
    'pclass',
    'sex',
    'age',
    'sibsp',
    'parch',
    'fare'
]

X = df[features]
y = df['survived']

print("Selected Features:")
print(features)

print("\nTarget:")
print("survived")

print("\nMissing Values:")
print(X.isnull().sum())


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

numeric_features = [
    'pclass',
    'age',
    'sibsp',
    'parch',
    'fare'
]

categorical_features = ['sex']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median'))
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

logistic_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)

print("Logistic Regression training completed!")

random_forest_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

random_forest_model.fit(X_train, y_train)

rf_predictions = random_forest_model.predict(X_test)

print("Random Forest training completed!")


results = pd.DataFrame({
    'Model': [
        'Logistic Regression',
        'Random Forest'
    ],

    'Accuracy': [
        accuracy_score(y_test, logistic_predictions),
        accuracy_score(y_test, rf_predictions)
    ],

    'Precision': [
        precision_score(y_test, logistic_predictions, zero_division=0),
        precision_score(y_test, rf_predictions, zero_division=0)
    ],

    'Recall': [
        recall_score(y_test, logistic_predictions, zero_division=0),
        recall_score(y_test, rf_predictions, zero_division=0)
    ],

    'F1 Score': [
        f1_score(y_test, logistic_predictions, zero_division=0),
        f1_score(y_test, rf_predictions, zero_division=0)
    ]
})

print("Model Performance Comparison")

print(results.round(4))

if results.loc[0, 'F1 Score'] >= results.loc[1, 'F1 Score']:
    best_model_name = 'Logistic Regression'
    best_predictions = logistic_predictions
else:
    best_model_name = 'Random Forest'
    best_predictions = rf_predictions

print("Best Model based on F1 Score:", best_model_name)

cm = confusion_matrix(y_test, best_predictions)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Did Not Survive', 'Survived']
)

disp.plot(cmap='Blues')

plt.title(f'Confusion Matrix - {best_model_name}')
plt.show()

print("Confusion Matrix:")
print(cm)

print("Total predictions:", cm.sum())
print("Test dataset size:", len(y_test))

best_row = results.loc[results['F1 Score'].idxmax()]

print("FINAL PROJECT FINDINGS")
print("----------------------")

print("Preferred Model:", best_row['Model'])

print("Accuracy:", round(best_row['Accuracy'], 4))
print("Precision:", round(best_row['Precision'], 4))
print("Recall:", round(best_row['Recall'], 4))
print("F1 Score:", round(best_row['F1 Score'], 4))

print("\nReason:")
print("The model with the higher F1 score is preferred "
      "because it provides a better balance between precision and recall.")