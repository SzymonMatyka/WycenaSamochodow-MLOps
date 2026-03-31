import pandas as pd
import xgboost as xgb
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

def train():

    df = pd.read_csv("../data/raw/cars.csv")

    X = df.drop('Selling_Price', axis=1)
    y = df['Selling_Price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    cat_features = X.select_dtypes(include='object').columns.tolist()
    num_features = X.select_dtypes(exclude='object').columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features),
            ('num', StandardScaler(), num_features)
        ]
    )

    model_params = {
        "n_estimators": 200,
        "learning_rate": 0.01,
        "max_depth": 7,
    }

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', xgb.XGBRegressor(**model_params)),
    ])

    mlflow.set_experiment("Car_Price_Prediction")

    with mlflow.start_run():

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print("MAE: ", mae )
        print("R2: ", r2)

        mlflow.log_params(model_params)
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("R2", r2)

        mlflow.sklearn.log_model(pipeline, "model")

        print("Logged to MLflow")

if __name__ == "__main__":
    train()