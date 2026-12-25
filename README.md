# E-Commerce Customer Purchase Prediction Using Logistic Regression

**Student:** SHALINI GHOSH | **Tools used:** Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter Notebook

## 1. Project overview
This project builds and evaluates a binary Logistic Regression classification model for ShopSmart to predict whether an e-commerce customer session results in a purchase (`1`) or no purchase (`0`). It helps marketing and product teams identify which customer and session attributes drive conversions and target checkout nudges more effectively.

## 2. Dataset
* **Source file:** `Ecommerce_Purchase_Prediction_Dataset.csv`
* **Size:** 10,000 rows and 19 columns (`0` duplicate rows)
* **Columns covered:** Customer profile (`Customer_ID`, `Age`, `Gender`, `Membership_Type`), session behavior (`Device_Type`, `Traffic_Source`, `Payment_Method`, `Session_Duration_Min`, `Pages_Viewed`, `Products_Viewed`, `Cart_Items`, `Cart_Value_INR`, `Discount_Percent`), customer history (`Previous_Orders`, `Days_Since_Last_Visit`, `Email_Open_Rate`, `Customer_Rating`, `Returns_Last_Year`), and binary target `Purchase` (`6,480` purchases and `3,520` non-purchases).

## 3. Data preparation
* Dropped identifier column `Customer_ID` so IDs are not treated as predictive features, and split the dataset into a stratified `80/20` train/test split (`8,000` training rows and `2,000` test rows, `random_state=42`) before fitting transformers to prevent data leakage.
* Imputed missing values using training-set medians for numeric columns and modes for categorical columns, capped numeric outliers using training-set IQR bounds (`Q1 - 1.5 * IQR` to `Q3 + 1.5 * IQR`), one-hot encoded categorical variables (`26` total model features), and standardized numeric columns with `StandardScaler` (`0` remaining missing values in both splits).

## 4. Model & metric definitions (`2,000` test sessions)
* **Model:** `LogisticRegression(max_iter=1000, random_state=42)` (intercept: `0.9549`)
* **Accuracy (`0.7025` / `70.25%`):** Share of all test sessions classified accurately (`(277 + 1,128) / 2,000`).
* **Precision (`0.7254`):** Share of predicted purchases that resulted in an actual purchase (`1,128 / (1,128 + 427)`).
* **Recall (`0.8704`):** Share of actual purchases captured by the model (`1,128 / (1,128 + 168)`).
* **F1-Score (`0.7913`):** Harmonic mean balancing Precision and Recall on `Purchase = 1`.
* **ROC-AUC (`0.7400`):** Ranking ability separating buyers (`1`) from non-buyers (`0`) across probability thresholds.
* **Confusion Matrix:** `277` True Negatives, `427` False Positives, `168` False Negatives, and `1,128` True Positives.

## 5. Key findings
1. **Strongest positive purchase drivers:** `Cart_Items` (coefficient `0.576954`, odds ratio `1.780607`), `Membership_Type_Premium` (`0.540972`, odds ratio `1.717676`), and `Cart_Value_INR` (`0.410553`, odds ratio `1.507651`) increase purchase odds most strongly, followed by `Session_Duration_Min` (`0.273255`), `Pages_Viewed` (`0.261263`), and `Products_Viewed` (`0.256001`).
2. **Strongest negative purchase drivers:** `Traffic_Source_Social Media` (`-0.343233`, odds ratio `0.709473`), `Traffic_Source_Referral` (`-0.326253`, odds ratio `0.721623`), `Traffic_Source_Organic` (`-0.323489`, odds ratio `0.723620`), `Traffic_Source_Paid Ads` (`-0.250863`), `Device_Type_Mobile` (`-0.219296`), and `Days_Since_Last_Visit` (`-0.213967`) lower purchase odds relative to reference categories.
3. **Strong buyer recall:** The model identifies `87.04%` of actual buyers (`1,128` of `1,296`) while maintaining `72.54%` precision on predicted purchases.

## 6. Recommendations
1. **Encourage cart additions and Premium upgrades:** Surface bundle suggestions and Premium membership trials during active sessions because `Cart_Items` and `Membership_Type_Premium` carry the highest positive odds ratios.
2. **Streamline mobile and social checkout:** Reduce form steps and page friction for `Mobile` and `Social Media` sessions to recover drop-offs in lower-converting segments.
3. **Target discounts by predicted probability:** Focus discount incentives on borderline sessions (`0.35–0.50` predicted purchase probability) rather than spending margin on high-probability shoppers (`>= 0.50`).

## 7. How to view & reproduce
* Open `ShopSmart_Purchase_Prediction.pdf` to review all outputs, charts, and tables directly without running code.
* To re-run the analysis locally, keep `Ecommerce_Purchase_Prediction_Dataset.csv` in the same folder as `ShopSmart_Purchase_Prediction.ipynb` and execute all cells in Python 3 with `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`.

## 8. Limitations
Logistic Regression models linear log-odds relationships on a single static session snapshot without product-category pricing or time-series seasonality, so non-linear models such as tree ensembles could be evaluated next for comparison.
