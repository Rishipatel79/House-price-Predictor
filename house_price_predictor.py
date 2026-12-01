"""
House Price Predictor - Module 2: Curve Fitting, Correlation & Regression
=========================================================================
A beginner-friendly Python project that predicts house prices based on area
using mathematical concepts from Module 2.

Concepts Covered:
- Least Squares Method
- Linear Curve Fitting (y = a + bx)
- Correlation Coefficient
- Regression Lines
- Scatter Plot Visualization
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Tuple, List
import json


class HousePricePredictor:
    """
    A class to predict house prices using linear regression (least squares method).

    Mathematical Foundation:
    - Best fit line: y = a + bx
    - Where:
        b = Sum((xi - xbar)(yi - ybar)) / Sum((xi - xbar)²)  (slope)
        a = ybar - b * xbar                            (intercept)
    - Correlation coefficient (r) measures strength of linear relationship
    """

    def __init__(self):
        self.slope = None          # b in y = a + bx
        self.intercept = None      # a in y = a + bx
        self.correlation = None    # r (correlation coefficient)
        self.r_squared = None      # R^2 (coefficient of determination)
        self.x_mean = None
        self.y_mean = None
        self.is_fitted = False

    def generate_sample_data(self, n_samples: int = 20, noise: float = 50000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic house data for demonstration.

        Args:
            n_samples: Number of data points
            noise: Random noise to make data realistic

        Returns:
            Tuple of (areas, prices)
        """
        np.random.seed(42)  # For reproducibility

        # Generate areas between 500 and 5000 sq ft
        areas = np.random.uniform(500, 5000, n_samples)

        # True relationship: price = 50000 + 150 * area + noise
        true_price = 50000 + 150 * areas
        prices = true_price + np.random.normal(0, noise, n_samples)

        # Ensure no negative prices
        prices = np.maximum(prices, 10000)

        return areas, prices

    def load_data_from_csv(self, filepath: str, area_col: str = 'area', price_col: str = 'price') -> Tuple[np.ndarray, np.ndarray]:
        """
        Load house data from a CSV file.

        Args:
            filepath: Path to CSV file
            area_col: Column name for area
            price_col: Column name for price

        Returns:
            Tuple of (areas, prices)
        """
        df = pd.read_csv(filepath)
        areas = df[area_col].values
        prices = df[price_col].values
        return areas, prices

    def fit(self, areas: np.ndarray, prices: np.ndarray) -> 'HousePricePredictor':
        """
        Fit the linear regression model using Least Squares Method.

        Mathematical Formula:
        b = Sum((xi - xbar)(yi - ybar)) / Sum((xi - xbar)²)
        a = ybar - b * xbar

        Args:
            areas: House areas (independent variable x)
            prices: House prices (dependent variable y)

        Returns:
            Self for method chaining
        """
        # Convert to numpy arrays if needed
        areas = np.array(areas, dtype=float)
        prices = np.array(prices, dtype=float)

        # Calculate means
        self.x_mean = np.mean(areas)
        self.y_mean = np.mean(prices)

        # Least Squares Calculations
        # Numerator: Sum((xi - xbar)(yi - ybar))
        numerator = np.sum((areas - self.x_mean) * (prices - self.y_mean))

        # Denominator: Sum((xi - xbar)²)
        denominator = np.sum((areas - self.x_mean) ** 2)

        # Slope (b) and Intercept (a)
        self.slope = numerator / denominator
        self.intercept = self.y_mean - self.slope * self.x_mean

        # Calculate Correlation Coefficient (r)
        # r = Sum((xi - xbar)(yi - ybar)) / sqrt(Sum(xi - xbar)² * Sum(yi - ybar)²)
        x_dev_squared = np.sum((areas - self.x_mean) ** 2)
        y_dev_squared = np.sum((prices - self.y_mean) ** 2)

        self.correlation = numerator / np.sqrt(x_dev_squared * y_dev_squared)

        # R-squared (Coefficient of Determination)
        self.r_squared = self.correlation ** 2

        self.is_fitted = True
        return self

    def predict(self, area: float) -> float:
        """
        Predict house price for a given area using the fitted line: y = a + bx

        Args:
            area: House area in sq ft

        Returns:
            Predicted price
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet. Call fit() first.")

        return self.intercept + self.slope * area

    def predict_batch(self, areas: np.ndarray) -> np.ndarray:
        """Predict prices for multiple areas."""
        return self.intercept + self.slope * areas

    def get_regression_equation(self) -> str:
        """Return the regression equation as a formatted string."""
        if not self.is_fitted:
            return "Model not fitted yet."
        return f"Price = {self.intercept:.2f} + {self.slope:.4f} * Area"

    def get_statistics(self) -> dict:
        """Return model statistics as a dictionary."""
        if not self.is_fitted:
            return {"error": "Model not fitted yet."}

        return {
            "intercept (a)": round(self.intercept, 2),
            "slope (b)": round(self.slope, 4),
            "correlation_coefficient (r)": round(self.correlation, 4),
            "r_squared (R^2)": round(self.r_squared, 4),
            "mean_area": round(self.x_mean, 2),
            "mean_price": round(self.y_mean, 2),
            "equation": self.get_regression_equation()
        }

    def interpret_correlation(self) -> str:
        """Provide human-readable interpretation of correlation."""
        if not self.is_fitted:
            return "Model not fitted yet."

        r = abs(self.correlation)
        if r >= 0.9:
            strength = "Very Strong"
        elif r >= 0.7:
            strength = "Strong"
        elif r >= 0.5:
            strength = "Moderate"
        elif r >= 0.3:
            strength = "Weak"
        else:
            strength = "Very Weak / No Correlation"

        direction = "Positive" if self.correlation > 0 else "Negative"

        return f"{direction} {strength} correlation (r = {self.correlation:.4f})"

    def calculate_residuals(self, areas: np.ndarray, prices: np.ndarray) -> np.ndarray:
        """Calculate residuals (actual - predicted)."""
        predicted = self.predict_batch(areas)
        return prices - predicted

    def plot_regression(self, areas: np.ndarray, prices: np.ndarray,
                       save_path: str = None, show: bool = False):
        """
        Create a comprehensive visualization with:
        - Scatter plot of actual data
        - Regression line
        - Statistics box
        - Residual plot
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet. Call fit() first.")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('House Price Predictor - Module 2 Analysis', fontsize=16, fontweight='bold')

        # Plot 1: Scatter plot with regression line
        ax1 = axes[0, 0]
        ax1.scatter(areas, prices, alpha=0.6, color='#2E86AB', s=80, label='Actual Data', edgecolors='white', linewidth=0.5)

        # Generate line for plotting
        x_line = np.linspace(min(areas), max(areas), 100)
        y_line = self.predict_batch(x_line)
        ax1.plot(x_line, y_line, color='#A23B72', linewidth=2.5, label=f'Regression Line: y = {self.intercept:.0f} + {self.slope:.2f}x')

        ax1.set_xlabel('Area (sq ft)', fontsize=11)
        ax1.set_ylabel('Price ($)', fontsize=11)
        ax1.set_title('Scatter Plot with Best-Fit Line (Least Squares)', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))

        # Plot 2: Residuals
        ax2 = axes[0, 1]
        predicted = self.predict_batch(areas)
        residuals = prices - predicted
        ax2.scatter(predicted, residuals, alpha=0.6, color='#F18F01', s=80, edgecolors='white', linewidth=0.5)
        ax2.axhline(y=0, color='red', linestyle='--', linewidth=1.5)
        ax2.set_xlabel('Predicted Price ($)', fontsize=11)
        ax2.set_ylabel('Residual ($)', fontsize=11)
        ax2.set_title('Residual Plot', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
        ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))

        # Plot 3: Correlation visualization
        ax3 = axes[1, 0]
        # Normalize for comparison
        areas_norm = (areas - np.min(areas)) / (np.max(areas) - np.min(areas))
        prices_norm = (prices - np.min(prices)) / (np.max(prices) - np.min(prices))

        ax3.scatter(areas_norm, prices_norm, alpha=0.6, color='#2E86AB', s=80, label='Normalized Data', edgecolors='white', linewidth=0.5)
        x_norm_line = np.linspace(0, 1, 100)
        y_norm_line = self.correlation * x_norm_line  # For standardized variables
        ax3.plot(x_norm_line, y_norm_line, color='#A23B72', linewidth=2.5, label=f'Correlation: r = {self.correlation:.4f}')
        ax3.set_xlabel('Normalized Area', fontsize=11)
        ax3.set_ylabel('Normalized Price', fontsize=11)
        ax3.set_title('Correlation Visualization (Standardized)', fontsize=12, fontweight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)

        # Plot 4: Statistics Summary
        ax4 = axes[1, 1]
        ax4.axis('off')

        stats = self.get_statistics()
        stats_text = f"""
MODEL STATISTICS
{'='*35}
Regression Equation:  Price = {stats['intercept (a)']:,.2f} + {stats['slope (b)']:.4f} * Area

Correlation Coefficient (r):  {stats['correlation_coefficient (r)']:.4f}
Coefficient of Determination (R^2):  {stats['r_squared (R^2)']:.4f}

Interpretation:
{self.interpret_correlation()}

R^2 = {stats['r_squared (R^2)']:.1%} of price variation
is explained by area.

Mean Area:  {stats['mean_area']:,.0f} sq ft
Mean Price:  ${stats['mean_price']:,.0f}

Least Squares Method:
  Minimizes Sum(y_i - yhat_i)^2
  (Sum of squared residuals)
        """

        ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#F5F5F5', edgecolor='#2E86AB', linewidth=1.5))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")

        if show:
            plt.show()

        return fig


def demonstrate_least_squares_calculation(areas: np.ndarray, prices: np.ndarray):
    """
    Step-by-step demonstration of the Least Squares calculation.
    This shows the mathematical process clearly for learning purposes.
    """
    print("\n" + "="*60)
    print("LEAST SQUARES METHOD - STEP BY STEP CALCULATION")
    print("="*60)

    n = len(areas)
    x_mean = np.mean(areas)
    y_mean = np.mean(prices)

    print(f"\nGiven Data Points (n = {n}):")
    print(f"{'Area (x)':>10} | {'Price (y)':>12} | {'x - xbar':>10} | {'y - ybar':>12} | {'(x-xbar)(y-ybar)':>14} | {'(x-xbar)^2':>10}")
    print("-" * 80)

    numerator_sum = 0
    denominator_sum = 0

    for i in range(min(5, n)):  # Show first 5 rows
        x_dev = areas[i] - x_mean
        y_dev = prices[i] - y_mean
        prod = x_dev * y_dev
        x_dev_sq = x_dev ** 2
        numerator_sum += prod
        denominator_sum += x_dev_sq
        print(f"{areas[i]:>10.1f} | {prices[i]:>12,.0f} | {x_dev:>10.1f} | {y_dev:>12,.0f} | {prod:>14,.0f} | {x_dev_sq:>10,.0f}")

    if n > 5:
        print(f"{'...':>10} | {'...':>12} | {'...':>10} | {'...':>12} | {'...':>14} | {'...':>10}")

    # Calculate totals
    x_dev_all = areas - x_mean
    y_dev_all = prices - y_mean
    numerator = np.sum(x_dev_all * y_dev_all)
    denominator = np.sum(x_dev_all ** 2)

    print("-" * 80)
    print(f"{'SUMS:':>10} | {'':>12} | {'':>10} | {'':>12} | {numerator:>14,.0f} | {denominator:>10,.0f}")

    # Final calculations
    slope = numerator / denominator
    intercept = y_mean - slope * x_mean

    print(f"\n{'Slope (b) = Sum((x-xbar)(y-ybar)) / Sum((x-xbar)^2)':<40} = {numerator:,.0f} / {denominator:,.0f} = {slope:.4f}")
    print(f"{'Intercept (a) = ybar - b*xbar':<40} = {y_mean:,.0f} - {slope:.4f} * {x_mean:.1f} = {intercept:.2f}")
    print(f"\nREGRESSION EQUATION: y = {intercept:.2f} + {slope:.4f}x")

    # Correlation
    y_dev_sq_sum = np.sum(y_dev_all ** 2)
    correlation = numerator / np.sqrt(denominator * y_dev_sq_sum)
    print(f"\nCorrelation (r) = Sum((x-xbar)(y-ybar)) / sqrt[Sum((x-xbar)^2) * Sum((y-ybar)^2)]")
    print(f"                = {numerator:,.0f} / sqrt[{denominator:,.0f} * {y_dev_sq_sum:,.0f}] = {correlation:.4f}")
    print(f"R^2 = {correlation**2:.4f} ({correlation**2*100:.1f}% of variance explained)")


def main():
    """Main function to run the House Price Predictor demo."""
    print("="*60)
    print("HOUSE PRICE PREDICTOR - MODULE 2 PROJECT")
    print("Curve Fitting, Correlation & Regression")
    print("="*60)

    # Create predictor instance
    predictor = HousePricePredictor()

    # Generate sample data
    print("\n[DATA] Generating sample house data...")
    areas, prices = predictor.generate_sample_data(n_samples=20, noise=50000)

    print(f"Generated {len(areas)} data points")
    print(f"Area range: {areas.min():.0f} - {areas.max():.0f} sq ft")
    print(f"Price range: ${prices.min():,.0f} - ${prices.max():,.0f}")

    # Demonstrate step-by-step least squares calculation
    demonstrate_least_squares_calculation(areas, prices)

    # Fit the model
    print("\n[MODEL] Fitting Linear Regression Model (Least Squares)...")
    predictor.fit(areas, prices)

    # Display results
    stats = predictor.get_statistics()
    print("\n" + "="*60)
    print("MODEL RESULTS")
    print("="*60)
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print(f"\n[CORR] {predictor.interpret_correlation()}")

    # Make predictions
    print("\n" + "="*60)
    print("PRICE PREDICTIONS")
    print("="*60)

    test_areas = [1000, 1500, 2000, 2500, 3000, 3500]
    print(f"{'Area (sq ft)':>12} | {'Predicted Price':>18}")
    print("-" * 35)
    for area in test_areas:
        price = predictor.predict(area)
        print(f"{area:>12,} | ${price:>16,.2f}")

    # Custom prediction - User Input
    print("\n[TIP] Try your own prediction!")
    try:
        user_input = input("Enter house area in sq ft (or press Enter to skip): ").strip()
        if user_input:
            user_area = float(user_input)
            if user_area > 0:
                predicted_price = predictor.predict(user_area)
                print(f"[HOUSE] Predicted price for {user_area:,.0f} sq ft: ${predicted_price:,.2f}")
            else:
                print("Area must be positive. Skipping.")
        else:
            print("Skipping custom prediction.")
    except ValueError:
        print("Invalid input. Please enter a number. Skipping custom prediction.")
    except KeyboardInterrupt:
        print("\nSkipping custom prediction.")
    except EOFError:
        # Handle non-interactive environments
        print("\nRunning in non-interactive mode. Skipping custom prediction.")
        print("Demo: For 2200 sq ft house:")
        predicted_price = predictor.predict(2200)
        print(f"[HOUSE] Predicted price for 2,200 sq ft: ${predicted_price:,.2f}")

    print("\nDone!")


if __name__ == "__main__":
    main()