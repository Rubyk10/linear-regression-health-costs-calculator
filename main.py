import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline 
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

# 1. Cargar el dataset
data = pd.read_csv("insurance.csv")

# 2. Separar las características y la variable  objetivo
X = data.drop("charges", axis=1)
y = data["charges"]

# 3. Dividir en train/test (80/20)
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)

# 4. Identificar columnas categóricas y numéricas
categorical_cols = ["sex", "smoker", "region"]
numeric_cols = ["age","bmi","children"]

# 5. Prepocesamiento (OneHotEncoder + escalado)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols)
    ]
)

# 6. Crear pipeline con regresión lineal
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        max_depth=10
    ))
])

# 7. Entrenar el modelo
model.fit(X_train,y_train)

# 8. Evaluar el modelo
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

print(f"Mean Absolute Error: {mae:.2f}")

# 9. Visualizar resultados
plt.scatter(y_test,y_pred,alpha=0.6)
plt.xlabel("Actual Expenses")
plt.ylabel("Predicted Expenses")
plt.title("Actual vs Predicted Health Costs")
plt.show()