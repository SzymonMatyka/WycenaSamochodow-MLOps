## 🛠️ Architektura Projektu i Technologie
* **Data Collection:** `Playwright` & `BeautifulSoup4` 
(Automatyczny scraping ogłoszeń z portalu Otomoto).

* **Data Engineering:** `Pandas` & `Numpy` 
(Czyszczenie danych, Regex, Log Transform).

* **Machine Learning:** `XGBoost` & `Scikit-learn` 
(Pipelines, GridSearchCV, One-Hot Encoding).

* **Experiment Tracking:** `MLflow` 
(Logowanie parametrów, metryk i artefaktów eksperymentów).

* **Model Serving:** `FastAPI` & `Pydantic` 
(Asynchroniczne REST API z twardą walidacją danych wejściowych).

* **Deployment:** `Docker` (Konteneryzacja środowiska produkcyjnego).

## 📊 O Modelu i Optymalizacji
Model został wytrenowany na autentycznych ogłoszeniach z polskiego rynku.
Używa algorytmu **XGBoost Regressor**.

**Kluczowe decyzje analityczne i inżynieryjne:**
1. **Log Transform:** Zastosowano transformację logarytmiczną
(`np.log1p`) na zmiennej docelowej (Cena). Rozwiązało to problem
prawoskośnego rozkładu cen i zoptymalizowało model pod kątem błędu
procentowego (MAPE), co drastycznie urealniło wycenę aut ze średniej i niższej półki.

2. **Early Stopping i Balans (Trade-off):** W drodze eksperymentów
zbadano modele wielkości do 10 000 estymatorów. Zdecydowano się na
wdrożenie wersji z 5 000 drzew ze względu na "Zasadę Brzytwy Ockhama"
– marginalny zysk dokładności nie usprawiedliwiał podwajania rozmiaru
modelu i czasu predykcji.

3. **Hiperparametry (Sweet Spot):** Model bazuje na tysiącach "słabych"
reguł (Decision Stumps). Optymalne parametry: `n_estimators: 5000`,
`max_depth: 3`, `learning_rate: 0.05`, `subsample: 0.8`.

* **Wyniki ewaluacji na zbiorze testowym:** * R2 Score: **~0.76**
  * MAE: **~18 300 PLN**

## 🚀 Jak uruchomić projekt lokalnie (Docker)

Projekt jest w pełni skonteneryzowany i gotowy do uruchomienia jednym poleceniem.

1. **Sklonuj repozytorium:**
   ```bash
   git clone [https://github.com/TwojNick/WycenaSamochodow-MLOps.git](https://github.com/TwojNick/WycenaSamochodow-MLOps.git)
   cd WycenaSamochodow-MLOps
   
2. **Zbuduj obraz Dockera:**
    ```bash
    docker build -t otomoto-api .

3. **Uruchom produkcyjne API:**
    ```bash
    docker run -p 8000:8000 otomoto-api

http://localhost:8000/docs. 
W interaktywnym interfejsie Swagger UI można wysłać żądanie wyceny 
dowolnego samochodu.