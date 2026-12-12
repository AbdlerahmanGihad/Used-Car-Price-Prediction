# Used Car Price Prediction: Beyond Model Accuracy

A research project that compares three regression models for predicting used-car selling prices, and checks **how much the results change** when the amount of training data changes and when the evaluation is repeated. It also includes a Streamlit web app.

**Live demo:** [Used Car Price Prediction – Streamlit app](https://used-car-price-prediction-a5hgsy3jmwmyihcwjqy4mt.streamlit.app/)

> The model is trained on the Indian CarDekho dataset. The USD conversion in the app is approximate (₹100 per $1), and predictions do not represent US market prices.

---

## 1. Research Contribution

**Research question:** How do training-set size and subset choice affect the performance and variability of Linear Regression, Decision Tree and Random Forest for used-car price prediction?

**Type of contribution:** a controlled, reproducible comparison study (not a new algorithm).

**What this project adds compared with typical notebooks on this dataset:**

- Three training sizes (50%, 75% and 100% of a 239-car training pool), all evaluated on one fixed 60-car test set.
- Five random seeds at 50% and 75%, reported as mean ± SD.
- Repeated cross-validation (5 folds × 10 repeats = 50 splits) on all 299 cars, with a mean-prediction baseline.
- Three metrics (MAE, RMSE, R²), so rankings can be compared across metrics.
- Hyperparameter tuning reported honestly, including where it did not help.

**Main findings:**

- On the fixed 60-car test set, Linear Regression had the lowest RMSE and highest R² (RMSE 2.429, R² 0.771).
- In the training-size experiments (50%, 75%, 100%), Linear Regression had the lowest mean RMSE and highest mean R² at every size.
- Under 5-fold cross-validation repeated 10 times on all 299 cars, the ranking changed: Random Forest was best (R² 0.905 ± 0.073), then Decision Tree (0.874 ± 0.112), then Linear Regression (0.825 ± 0.080). A mean-prediction baseline scored about zero (R² −0.022 ± 0.027).
- A single split can therefore give a different ranking from repeated evaluation. More training data also did not improve every model or metric.

Results apply to this dataset and setup only. See [Limitations](#8-limitations).

---

## 2. Dataset

- **Source:** [Vehicle Dataset from CarDekho (Kaggle, by Nehal Birla)](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
- **Size:** 301 rows and 9 columns. After removing 2 duplicate rows: **299 rows**.
- **Target:** `Selling_Price` (in lakh Indian rupees)
- **Features:**

| Column | Description |
|---|---|
| `Car_Name` | Name of the car (98 distinct values) |
| `Year` | Manufacturing year |
| `Present_Price` | Current showroom price (lakh INR) |
| `Kms_Driven` | Distance driven (km) |
| `Fuel_Type` | Petrol, Diesel or CNG |
| `Seller_Type` | Dealer or Individual |
| `Transmission` | Manual or Automatic |
| `Owner` | Number of previous owners |

The raw file is in `Data/Raw/` and the cleaned file is in `Data/Processed/`.

---

## 3. Method

1. **Cleaning:** remove 2 duplicate rows (no missing values).
2. **Split:** 80/20 train/test split with `random_state=42` → 239 training cars (the "training pool") and 60 test cars (the fixed test set).
3. **Preprocessing:** one-hot encoding of the categorical columns (`handle_unknown="ignore"`); numeric columns passed through unscaled. This gives 96 input columns. Preprocessing is inside a scikit-learn `Pipeline`, so it is fitted on training data only (no leakage).
4. **Models:** Linear Regression, Decision Tree (`random_state=42`), Random Forest (200 trees, `random_state=42`).
5. **Training-size experiment:** train on 50% (119 cars), 75% (179 cars) and 100% (239 cars) of the training pool and test on the same 60 cars. Five seeds (`42, 10, 20, 30, 40`) choose different subsets at 50% and 75%. At 100% the data is identical, so the SD is 0 (this is not evidence of stability).
6. **Tuning:** `GridSearchCV` (5-fold, negative RMSE) for the Decision Tree only. Grid: `max_depth` {3, 5, 7, 10, None}, `min_samples_split` {2, 5, 10}, `min_samples_leaf` {1, 2, 4}.
7. **Repeated cross-validation:** `RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)` on all 299 cars, including a mean-prediction baseline (`DummyRegressor`).
8. **Metrics:** MAE, RMSE and R². Errors are in lakh INR.

---

## 4. Results

### 4.1 Fixed test set (60 cars)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 1.411 | **2.429** | **0.771** |
| Decision Tree | **1.337** | 2.968 | 0.658 |
| Random Forest | 1.370 | 3.303 | 0.577 |
| Tuned Decision Tree | 1.510 | 3.134 | 0.619 |

Best Decision Tree parameters: `max_depth=5`, `min_samples_leaf=1`, `min_samples_split=2` (cross-validation RMSE 1.558). Tuning did not improve the test result.

### 4.2 Training-size experiment (mean ± SD over 5 seeds)

| Training size | Model | MAE | RMSE | R² |
|---|---|---|---|---|
| 50% | Linear Regression | 1.553 ± 0.191 | 2.658 ± 0.406 | 0.721 ± 0.090 |
| 50% | Decision Tree | 1.472 ± 0.319 | 2.974 ± 0.588 | 0.646 ± 0.131 |
| 50% | Random Forest | 1.341 ± 0.249 | 2.969 ± 0.505 | 0.650 ± 0.114 |
| 75% | Linear Regression | 1.459 ± 0.106 | 2.550 ± 0.263 | 0.746 ± 0.053 |
| 75% | Decision Tree | 1.272 ± 0.192 | 2.885 ± 0.522 | 0.669 ± 0.106 |
| 75% | Random Forest | 1.381 ± 0.079 | 3.279 ± 0.145 | 0.582 ± 0.037 |
| 100% | Linear Regression | 1.411 ± 0.000 | 2.429 ± 0.000 | 0.771 ± 0.000 |
| 100% | Decision Tree | 1.337 ± 0.000 | 2.968 ± 0.000 | 0.658 ± 0.000 |
| 100% | Random Forest | 1.370 ± 0.000 | 3.303 ± 0.000 | 0.577 ± 0.000 |

### 4.3 Repeated cross-validation (5 folds × 10 repeats, all 299 cars)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Mean baseline | 3.387 ± 0.347 | 4.918 ± 0.863 | −0.022 ± 0.027 |
| Linear Regression | 1.185 ± 0.223 | 1.997 ± 0.628 | 0.825 ± 0.080 |
| Decision Tree | 0.752 ± 0.191 | 1.622 ± 0.802 | 0.874 ± 0.112 |
| Random Forest | **0.651 ± 0.181** | **1.453 ± 0.686** | **0.905 ± 0.073** |

The ranking is different from the fixed test set in 4.1. On the fixed split, a few cars with large errors had a strong effect on Random Forest's RMSE, so a single 60-car test set can mislead.

Figures are saved in `reports/figures/`.

---

## 5. Reproduce the Results

**Tested with:** Python 3.[__] and the package versions pinned in `requirements.txt`.

```bash
git clone https://github.com/AbdlerahmanGihad/Used-Car-Price-Prediction.git
cd Used-Car-Price-Prediction
python -m venv venv
# Windows: venv\Scripts\activate      Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Run the notebooks in `notebooks/` **in this order** (each one works from the project root's data files):

| Order | Notebook | What it does |
|---|---|---|
| 1 | `01_preprocessing.ipynb` | Cleans the data and saves `Data/Processed/cleaned_car_data.csv` |
| 2 | `02_eda.ipynb` | Exploratory data analysis and figures |
| 3 | `03_modeling.ipynb` | Trains the models, tunes the Decision Tree, runs the training-size experiment, saves models and `reports/*.csv` |
| 4 | `04_evaluation.ipynb` | Final evaluation of the saved model |
| 5 | `05_repeated_cv.ipynb` | Repeated cross-validation and mean baseline |

**Random seeds used:** `42` (train/test split, Decision Tree, Random Forest, cross-validation) and `42, 10, 20, 30, 40` (training-subset sampling).

---

## 6. Streamlit App

Enter a car's details and get an estimated selling price in USD.

```bash
streamlit run app/app.py
```

The app loads `Models/best_model.pkl` (Linear Regression trained on the 239-car training pool). If the model predicts a negative price, the app shows a warning instead of a price.

---

## 7. Project Structure

```text
Used-Car-Price-Prediction/
├── app/
│   └── app.py
├── Data/
│   ├── Raw/
│   │   └── car data.csv
│   └── Processed/
│       └── cleaned_car_data.csv
├── Models/
│   ├── best_model.pkl
│   └── linear_regression_model.pkl
├── notebooks/
│   ├── 01_preprocessing.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_modeling.ipynb
│   ├── 04_evaluation.ipynb
│   └── 05_repeated_cv.ipynb
├── Proposals/
├── reports/
│   ├── figures/
│   ├── final_evaluation.csv
│   ├── model_comparison.csv
│   ├── repeated_experiment_results.csv
│   ├── repeated_cv_summary.csv
│   └── repeated_cv_per_split.csv
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 8. Limitations

- Small dataset: 299 cars after cleaning, and only the Indian used-car market.
- The training-size experiments use one fixed 60-car test set, so they do not show variation across test sets. Repeated cross-validation (4.3) shows that rankings can change.
- Only five seeds at 50% and 75%; the SD at 100% is 0 only because the data is identical.
- `Car_Name` has 98 values, and 13 of the 60 test cars have a name not seen in training, so they get no name-specific information from the encoder.
- Linear Regression predicted negative prices for 7 of the 60 test cars.
- Only the Decision Tree was tuned; Random Forest used fixed settings.
- Important factors such as vehicle condition, accident history and maintenance records are not in the data.
- The USD conversion uses an approximate rate and ignores differences between car markets. Predictions are estimates, not market prices.

## 9. Future Work

- Test more models (XGBoost, LightGBM, CatBoost) and tune Random Forest.
- Use larger and more varied datasets and add features such as condition and accident history.
- Prevent negative price predictions.
- Use a current exchange rate in the app.

---

## Author

**Abdelrahman Gihad**
GitHub: [AbdlerahmanGihad](https://github.com/AbdlerahmanGihad) · Repository: [Used-Car-Price-Prediction](https://github.com/AbdlerahmanGihad/Used-Car-Price-Prediction)
