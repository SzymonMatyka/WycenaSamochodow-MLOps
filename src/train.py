import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import os
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score


def train_model():
    print("1. Wczytywanie wyczyszczonych danych...")
    df = pd.read_csv("data/raw/otomoto_cars.csv")

    X = df.drop(columns=['Selling_Price'])
    y = df['Selling_Price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("2. Budowanie Pipeline'u (Transformacje danych)...")
    numeric_features = ['Year', 'KM_Driven']
    categorical_features = ['Brand', 'Model', 'Fuel', 'Transmission']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', XGBRegressor(random_state=42))
    ])

    print("3. Definiowanie siatki parametrów (GridSearch)...")
    param_grid = {
        'model__n_estimators': [50, 100, 200],
        'model__max_depth': [3, 5, 7],
        'model__learning_rate': [0.05, 0.1, 0.2]
    }

    print("4. Konfiguracja MLflow...")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Otomoto_XGBoost_Tuning")

    mlflow.sklearn.autolog()

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=3,
        scoring='neg_mean_absolute_error',
        n_jobs=-1,
        verbose=1
    )

    with mlflow.start_run(run_name="GridSearch_Optimization"):
        print("\nRozpoczynam testowanie parametrów (81 treningów). To może potrwać 1-2 minuty...\n")
        grid_search.fit(X_train, y_train)

        print("\n--- PODSUMOWANIE ---")
        print(f"Najlepsze znalezione parametry: {grid_search.best_params_}")

        best_model = grid_search.best_estimator_
        predictions = best_model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        print(f"Średni błąd przewidywania ceny (MAE): {mae:.2f} PLN")
        print(f"Skuteczność modelu (R2 Score): {r2:.4f}")

        os.makedirs("best_model", exist_ok=True)
        joblib.dump(best_model, "best_model/model.pkl")
        print("Model produkcyjny zapisany w best_model/model.pkl!")


if __name__ == "__main__":
    train_model()