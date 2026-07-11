# 🚀 Multi-Domain Machine Learning Portfolio

All three ML projects have been successfully completed, featuring full data pipelines, predictive models, and comprehensive analysis.

## 📋 Quick Summary

| Project | Type | Best Model | Performance |
|---------|------|-----------|-------------|
| **Part A: Property Price** | Regression | Multiple Linear Regression | R² = 0.5362, RMSE = $77,961 |
| **Part B: Customer Churn** | Classification | Random Forest | Accuracy = 79.56%, ROC-AUC = 0.8401 |
| **Part C: Disease Detection** | Classification | Random Forest | Accuracy = 73.19%, ROC-AUC = 0.7981 |

---

## 📂 Repository Structure

### 💻 Source Code
*   **ML_Projects_Complete.py:** An executable Python script (~850 lines) containing all three projects in sequence.
*   Features complete EDA, preprocessing, model training, evaluation, and visualization generation.
*   **Usage:** Run `python ML_Projects_Complete.py`.

### 📊 Raw Data Files
*   **Property Price Dataset:** 20,640 samples; predicts `median_house_value`.
*   **Customer Churn Dataset:** 7,043 samples; maps demographic/service data to churn targets.
*   **Disease Detection Dataset:** 70,000 samples; evaluates health metrics against a binary disease target.

### 📊 Visualizations
*   Includes 10 publication-quality PNG files.
*   Covers Exploratory Data Analysis (EDA), confusion matrices, ROC curves, and feature importance rankings for all three domains.

### 📄 Documentation
*   **PROJECT_REPORT.md:** Executive summary, business contexts, model evaluations, and recommendations.
*   **IMPLEMENTATION_GUIDE.md:** Technical manual for the pipeline, metrics, and troubleshooting.
*   **REQUIREMENTS.txt:** Full list of Python dependencies.

---

## 📈 Key Results Summary

### Part A: Property Price Prediction (Regression)
*   **Best Model:** Multiple Linear Regression explaining 53.62% of variance (R² = 0.5362).
*   **Business Impact:** Data-driven property pricing for real estate and investment.

### Part B: Customer Churn Prediction (Classification)
*   **Best Model:** Random Forest (Accuracy: 79.56%, ROC-AUC: 0.8401).
*   **Business Impact:** Identifies a potential $2–3M revenue retention opportunity.

### Part C: Early Disease Detection (Classification)
*   **Best Model:** Random Forest (Accuracy: 73.19%, ROC-AUC: 0.7981).
*   **Medical Impact:** Facilitates early detection for preventive clinical care.

---

## 🔧 Technical Stack
*   **Frameworks:** Python 3.12, scikit-learn 1.3+, pandas 2.0+, numpy 1.24+.
*   **Visualization:** Matplotlib 3.7+ and Seaborn 0.12+.
*   **Methodology:** 80/20 stratified train-test splits, cross-validation, and rigorous feature importance analysis.


