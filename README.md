# 🏠 House Price Predictor

**Module 2: Curve Fitting, Correlation & Regression**  
A beginner-friendly Python project that predicts house prices based on area using mathematical concepts from your curriculum.

---

## 📚 Mathematical Concepts Covered

| Module 2 Topic | Project Application |
|----------------|---------------------|
| **Least Squares** | Find the best-fit line minimizing Σ(yᵢ - ŷᵢ)² |
| **Linear Curve Fitting** | Model: `y = a + bx` (Price = intercept + slope × Area) |
| **Correlation** | Pearson's r: strength of area-price relationship |
| **Regression** | Predict house prices for new areas |
| **Scatter Plot** | Visualize property data with regression line |

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Predictor
```bash
python house_price_predictor.py
```

---

## 📖 Mathematical Background

### Least Squares Method
The method finds the line `y = a + bx` that minimizes the **sum of squared residuals**:

```
S = Σ(yᵢ - ŷᵢ)² = Σ(yᵢ - (a + bxᵢ))²
```

**Slope (b)** and **Intercept (a)**:
```
b = Σ((xᵢ - x̄)(yᵢ - ȳ)) / Σ((xᵢ - x̄)²)
a = ȳ - b·x̄
```

### Correlation Coefficient (r)
Measures the strength and direction of linear relationship:
```
r = Σ((xᵢ - x̄)(yᵢ - ȳ)) / √[Σ(xᵢ - x̄)² · Σ(yᵢ - ȳ)²]
```

| |r| Value | Interpretation |
|---|--------|----------------|
| 0.9 - 1.0 | Very Strong |
| 0.7 - 0.9 | Strong |
| 0.5 - 0.7 | Moderate |
| 0.3 - 0.5 | Weak |
| 0.0 - 0.3 | Very Weak / None |

### Coefficient of Determination (R²)
```
R² = r²
```
Percentage of variance in price explained by area.

---

## 💻 Usage Examples

### Basic Usage
```python
from house_price_predictor import HousePricePredictor
import numpy as np

# Create predictor
predictor = HousePricePredictor()

# Your data (area in sq ft, price in $)
areas = np.array([1000, 1500, 2000, 2500, 3000])
prices = np.array([200000, 275000, 350000, 425000, 500000])

# Fit the model
predictor.fit(areas, prices)

# Make predictions
print(predictor.predict(1800))     # Single prediction
print(predictor.predict_batch([1200, 2200]))  # Batch predictions

# Get statistics
print(predictor.get_statistics())
print(predictor.get_regression_equation())
```

### Load from CSV
```python
# CSV format: area,price
# 1000,200000
# 1500,275000
# ...

areas, prices = predictor.load_data_from_csv('house_data.csv')
predictor.fit(areas, prices)
```

### Generate Visualization
```python
predictor.plot_regression(areas, prices, save_path='analysis.png')
```

---

## 📊 Output Files

| File | Description |
|------|-------------|
| `house_price_analysis.png` | 4-panel visualization (scatter + regression, residuals, correlation, statistics) |
| `model_summary.json` | Model parameters and statistics in JSON format |

---

## 🎯 Sample Output

```
============================================================
LEAST SQUARES METHOD - STEP BY STEP CALCULATION
============================================================

Given Data Points (n = 20):
   Area (x) |    Price (y) |   x - x̄ |     y - ȳ |  (x-x̄)(y-ȳ) |    (x-x̄)²
  1234.5    |   234,567    |  -456.7  |  -12,345  |   5,643,210  |  208,567
  ...

Slope (b) = Σ(x-x̄)(y-ȳ) / Σ(x-x̄)² = 45,678,901 / 12,345,678 = 148.5234
Intercept (a) = ȳ - b·x̄ = 450,000 - 148.5234 × 2750.3 = 46,234.56

REGRESSION EQUATION: y = 46234.56 + 148.5234x

Correlation (r) = 0.9234
R² = 0.8527 (85.27% of variance explained)
```

---

## 📁 Project Structure

```
House price Predictor/
├── house_price_predictor.py   # Main implementation
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── house_price_analysis.png   # Generated visualization
└── model_summary.json         # Generated model summary
```

---

## 🧮 Key Formulas Reference

| Concept | Formula |
|---------|---------|
| **Mean** | x̄ = Σxᵢ/n, ȳ = Σyᵢ/n |
| **Deviation** | xᵢ - x̄, yᵢ - ȳ |
| **Slope (b)** | Σ(xᵢ-x̄)(yᵢ-ȳ) / Σ(xᵢ-x̄)² |
| **Intercept (a)** | ȳ - b·x̄ |
| **Correlation (r)** | Σ(xᵢ-x̄)(yᵢ-ȳ) / √[Σ(xᵢ-x̄)²·Σ(yᵢ-ȳ)²] |
| **R²** | r² |
| **Prediction** | ŷ = a + bx |
| **Residual** | eᵢ = yᵢ - ŷᵢ |

---

## 🎓 Learning Objectives Achieved

✅ Understand and implement Least Squares Method  
✅ Derive linear regression equation `y = a + bx`  
✅ Calculate and interpret correlation coefficient  
✅ Make predictions using regression model  
✅ Visualize data with scatter plots and regression lines  
✅ Analyze residuals for model validation  
✅ Compute coefficient of determination (R²)

---

## 📝 For Your Assignment

This project demonstrates:
1. **Curve Fitting**: Linear model `y = a + bx` fitted via least squares
2. **Correlation**: Pearson's r measuring area-price relationship
3. **Regression**: Price prediction for new house areas
4. **Visualization**: Scatter plot with best-fit line

Run the script and observe the step-by-step calculation output to understand the mathematical process!

---

*Built for Module 2: Curve Fitting, Correlation and Regression*