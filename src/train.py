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

    df = df[(df['Selling_Price'] >= 3000) & (df['Selling_Price'] <= 800000)]

    X = df.drop(columns=['Selling_Price'])
    y_log = np.log1p(df['Selling_Price'])

    X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.2, random_state=42)

    print("2. Budowanie Pipeline'u...")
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

    # Zabawa parametrami nie ma już sensu - algorytm chcę zbudować 10k+ drzew -- ale błąd zmniejsza nam się o ~150pln
    # przy aucie kilkadziesiąt k
    param_grid = {
        'model__n_estimators': [5000],
        'model__max_depth': [3],
        'model__learning_rate': [0.05],
        'model__subsample': [0.8],
        'model__colsample_bytree': [0.8],
        'model__min_child_weight': [1]
    }

    print("4. Konfiguracja MLflow...")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Otomoto_Log_XGBoost")

    mlflow.sklearn.autolog()

    grid_search = GridSearchCV(
        pipeline, param_grid, cv=3, scoring='neg_mean_absolute_error', n_jobs=-1
    )

    with mlflow.start_run(run_name="Log_Transform_Optimization"):
        print("\nRozpoczynam trening na zlogarytmowanych cenach...")
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_

        predictions_log = best_model.predict(X_test)

        predictions_pln = np.expm1(predictions_log)
        y_test_pln = np.expm1(y_test)

        mae = mean_absolute_error(y_test_pln, predictions_pln)
        r2 = r2_score(y_test_pln, predictions_pln)

        print("\n--- PODSUMOWANIE (w prawdziwych PLN) ---")
        print(f"Najlepsze parametry: {grid_search.best_params_}")
        print(f"Średni błąd przewidywania ceny (MAE): {mae:.2f} PLN")
        print(f"Skuteczność modelu (R2 Score): {r2:.4f}")

        os.makedirs("best_model", exist_ok=True)
        joblib.dump(best_model, "best_model/model.pkl")
        print("Nowy, inteligentny model produkcyjny zapisany!")


if __name__ == "__main__":
    train_model()