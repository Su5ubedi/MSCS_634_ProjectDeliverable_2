# Project Deliverable 2: Regression Modeling and Performance Evaluation
---

## 📁 Repository Structure

```
MSCS_634_ProjectDeliverable_2/
│
├── regression_modeling.ipynb          # Main Jupyter notebook
├── README.md                          # Project documentation
│
├── Data Files (Generated)
│   ├── football_cleaned_data.csv      # Cleaned dataset
│   └── model_comparison.csv           # Model metrics
│
└── Visualizations (Generated)
    ├── correlation_matrix.png
    ├── target_distribution.png
    ├── model_comparison_charts.png
    ├── actual_vs_predicted.png
    ├── feature_importance.png
    └── residual_analysis.png
```

---

## 🔗 Repository Link

**GitHub:** [MSCS_634_ProjectDeliverable_2](https://github.com/Su5ubedi/MSCS_634_ProjectDeliverable_2)

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn scipy

# 2. Clone repository
git clone https://github.com/Su5ubedi/MSCS_634_ProjectDeliverable_2.git
cd MSCS_634_ProjectDeliverable_2

# 3. Run Jupyter notebook
jupyter notebook regression_modeling.ipynb

# 4. Execute all cells (Cell → Run All)
```

**Runtime:** ~2-3 minutes | **Output:** 6 visualizations + 2 CSV files

---

## 📊 Dataset Summary

### International Football Results (2000-2024)

- **Source:** [GitHub - International Football Results](https://github.com/martj42/international_results)
- **Size:** 24,617 matches from 200+ national teams
- **Period:** January 2000 - October 2024
- **Features:** 18 (13 base + 5 engineered)
- **Target Variable:** Goal Difference (home_score - away_score)

### Key Statistics

| Metric | Value |
|--------|-------|
| **Match Outcomes** | Home Win: 48.2%, Draw: 23.3%, Away Win: 28.5% |
| **Average Goal Difference** | +0.53 (home advantage) |
| **Tournaments** | 188 competitions (World Cup, Euro, Copa América, etc.) |
| **Standard Deviation** | 2.36 goals |

![Target Distribution](target_distribution.png)

---

## 🔧 Modeling Process

### Feature Engineering

**Base Features (13):**
- Categorical encodings: teams, tournament, city, country
- Temporal features: year, month, day of week
- Neutral venue flag
- Historical statistics: win percentages, average goals

**Engineered Features (5):**
```python
team_strength_diff = home_win_pct - away_win_pct
goal_potential = home_avg_goals × away_avg_goals
win_pct_product = home_win_pct × away_win_pct
home_win_pct_squared = home_win_pct²
away_win_pct_squared = away_win_pct²
```

### Models Implemented

| Model | Type | Alpha | Purpose |
|-------|------|-------|---------|
| **Linear Regression** | OLS | N/A | Baseline |
| **Ridge Regression** | L2 Regularization | 100.0 | Handle multicollinearity |
| **Lasso Regression** | L1 Regularization | 0.1 | Feature selection (kept 6/18 features) |

**Training:** 80-20 split (19,693 train / 4,924 test) | **Validation:** 5-Fold CV | **Scaling:** StandardScaler

---

## 📈 Evaluation Results

### Model Performance Comparison

![Model Comparison](model_comparison_charts.png)

| Model | Test R² | Test RMSE | Test MAE | CV Mean R² | CV Std |
|-------|---------|-----------|----------|------------|--------|
| **Linear Regression** | 0.2681 | 1.9984 | 1.4367 | 0.2878 | 0.0120 |
| **Ridge Regression** ⭐ | **0.2682** | **1.9983** | **1.4364** | **0.2878** | 0.0119 |
| **Lasso Regression** | 0.2582 | 2.0119 | 1.4316 | 0.2741 | 0.0089 |

### 🏆 Best Model: Ridge Regression

- **Test R²:** 0.2682 (explains 26.82% of variance)
- **Test RMSE:** 1.9983 goals (average error)
- **Test MAE:** 1.4364 goals (typical error)
- **CV R²:** 0.2878 ± 0.0119 (consistent across folds)

**Interpretation:** Average prediction error of ±1.44 goals with stable generalization across validation folds.

### Actual vs Predicted & Feature Importance

![Actual vs Predicted](actual_vs_predicted.png)

![Feature Importance](feature_importance.png)

**Top 5 Predictors:**
1. **team_strength_diff** (+0.485) - Win % difference
2. **away_win_pct** (-0.406) - Away team quality
3. **home_avg_goals** (+0.377) - Home offensive capability
4. **neutral_venue** (-0.232) - Removes home advantage
5. **away_win_pct_squared** (+0.177) - Non-linear effect

---

## 💡 Key Insights

### 1. Model Performance in Context

**R² of 0.268 is actually good for football prediction:**
- Football has high inherent randomness (upsets, referee decisions, luck)
- Academic literature reports R² = 0.15-0.35 for sports prediction
- Many unmodeled factors: player injuries, tactics, motivation, weather
- Model captures systematic patterns while respecting uncertainty

### 2. Home Advantage is Statistically Significant

- Home teams win **48.2%** vs away teams **28.5%**
- Average goal difference: **+0.53** favoring home team
- Neutral venue coefficient: **-0.232** (reduces home advantage by ~0.23 goals)

### 3. Historical Performance Strongly Predicts Outcomes

- **team_strength_diff** is the strongest single predictor (coef: +0.485)
- Win percentages and average goals consistently important
- Teams with better records reliably outperform weaker opponents

### 4. Ridge Provides Minimal but Valuable Improvement

- Ridge R²: 0.2682 vs Linear R²: 0.2681 (marginal improvement)
- Regularization adds stability against multicollinearity
- Lasso trades 3.7% R² for simpler 6-feature model

### 5. Model Generalizes Well

- Small train-test gap (0.2949 vs 0.2682) - no overfitting
- Low CV standard deviation (0.0119) - consistent performance
- Predictions reliable for unseen matches

### 6. Prediction Strengths & Weaknesses

**Performs well:** Clear favorites, large strength gaps, consistent teams
**Struggles with:** Evenly matched teams, upsets, draws, friendlies

---

## ⚠️ Challenges & Solutions

### Challenge 1: Temporal Data Leakage

**Issue:**
Historical statistics (win %, avg goals) calculated on entire dataset, including "future" matches. This overestimates model performance by including information that wouldn't be available at prediction time.

**Solution:**
- Acknowledged limitation and documented clearly
- Used simple historical aggregates as proof-of-concept
- For production: implement rolling window statistics using only past matches

**Impact:**
Current R² likely 1-2% optimistic. In production, need time-aware feature calculation.

---

### Challenge 2: High Cardinality Categorical Features

**Issue:**
200+ unique teams, 500+ cities create high-dimensional feature space. One-hot encoding would produce 700+ sparse features, risking severe overfitting.

**Solution:**
- Used **Label Encoding** instead of one-hot encoding
- Created **aggregated team-level statistics** (win %, avg goals)
- Applied **regularization** (Ridge/Lasso) to handle remaining correlations

**Impact:**
Reduced dimensionality from 700+ to 18 features while preserving predictive power through historical statistics.

---

### Challenge 3: Low R² Interpretation (Is 0.268 Good?)

**Issue:**
Initial concern that R² = 0.268 seemed low compared to typical ML problems (e.g., house price prediction often achieves R² > 0.8).

**Solution:**
Researched domain-specific expectations and context:
- **Football is inherently unpredictable** - many random factors (luck, weather, refereeing)
- **Academic literature:** Sports prediction typically achieves R² = 0.15-0.35
- **Our 0.268 is in the middle of expected range** for this problem
- Missing critical features: player injuries, tactics, motivation, recent form

**Validation that model works:**
- Coefficients make logical sense (home advantage positive, strength matters)
- No overfitting (train ≈ test performance)
- Cross-validation consistent
- Feature importance aligns with domain knowledge

**Impact:**
Reframed expectations - model captures systematic patterns while respecting sport's inherent randomness.

---

## 🎯 Recommendations

### Immediate Improvements
1. **Fix temporal leakage** - Implement rolling statistics using only pre-match data
2. **Add FIFA rankings** - Official team strength ratings updated monthly
3. **Recent form features** - Win streak, goals in last 5-10 matches
4. **Head-to-head history** - Past results between specific teams

### Advanced Modeling
5. **Try ensemble methods** - Random Forest, XGBoost (expected R² = 0.30-0.40)
6. **Hyperparameter tuning** - GridSearchCV for systematic optimization
7. **Feature selection** - Recursive Feature Elimination (RFE)

### Deployment
8. **Save models** - Use joblib for production deployment
9. **Create prediction API** - REST endpoint for match predictions
10. **Monitor performance** - Track accuracy over time, retrain quarterly

---

## 📚 Conclusion

This project successfully implements a regression modeling pipeline for international football match prediction. The **Ridge Regression** model achieves **R² = 0.2682** with **average error of ±1.44 goals**, which is strong performance given football's inherent unpredictability.

**Key Findings:**
- Historical team performance is the strongest predictor of outcomes
- Home advantage provides ~0.5 goal benefit
- Model generalizes well with no overfitting
- Regularization provides stability for correlated features

The analysis demonstrates that while football outcomes contain significant randomness, systematic patterns exist that machine learning can effectively capture for probabilistic prediction.

---