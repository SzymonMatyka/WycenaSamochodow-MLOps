import pandas as pd


def clean_car_models(filepath="../../data/raw/otomoto_cars.csv"):
    print("Wczytywanie danych...")
    df = pd.read_csv(filepath)

    unique_before = df['Model'].nunique()
    print(f"Unikalne modele PRZED: {unique_before}")

    df['Model'] = df['Model'].apply(lambda x: str(x).split(' ')[0] if pd.notnull(x) else x)
    df = df[(df['Selling_Price'] >= 3000) & (df['Selling_Price'] <= 800000)]

    unique_after = df['Model'].nunique()
    print(f"Unikalne modele PO: {unique_after}")

    df.to_csv(filepath, index=False)
    print("Zapisano wyczyszczone dane. Gotowe do treningu!")


if __name__ == "__main__":
    clean_car_models()