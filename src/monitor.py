import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
import warnings

warnings.filterwarnings('ignore')

# Symulacja wykrywania Data Drift --> ręczne zwiększenie przebiegu x3

def generate_drift_report():
    df = pd.read_csv('data/raw/cars.csv')

    reference_data = df.iloc[:2000].copy()
    current_data = df.iloc[2000:].copy()

    current_data['KM_Driven'] = current_data['KM_Driven'] * 3


    report = Report(metrics=[DataDriftPreset()])
    my_eval = report.run(reference_data=reference_data, current_data=current_data)

    my_eval.save_html('drift_report.html')
    print("Done")


if __name__ == "__main__":
    generate_drift_report()