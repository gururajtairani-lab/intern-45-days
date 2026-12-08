"""
Day 2 - Linear Regression with Gradient Descent (NumPy only, no scikit-learn)

Model:      h(x) = theta0 + theta1 * x
Cost:       J(theta) = (1 / 2m) * sum((h(x) - y)^2)
Update:     theta := theta - alpha * (1/m) * X^T (X theta - y)
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------- 1. Make some fake data: y = 4 + 3x + noise ----------
np.random.seed(42)
m = 100                                   # number of examples
x = 2 * np.random.rand(m, 1)              # inputs between 0 and 2
y = 4 + 3 * x + np.random.randn(m, 1)     # true line + noise

# Add a column of 1s so theta0 acts as the intercept
X = np.hstack([np.ones((m, 1)), x])       # shape (m, 2)


# ---------- 2. Cost function ----------
def compute_cost(X, y, theta):
    m = len(y)
    errors = X @ theta - y
    return (1 / (2 * m)) * np.sum(errors ** 2)


# ---------- 3. Gradient descent ----------
def gradient_descent(X, y, theta, alpha, iterations):
    m = len(y)
    cost_history = []
    for i in range(iterations):
        gradient = (1 / m) * X.T @ (X @ theta - y)
        theta = theta - alpha * gradient
        cost_history.append(compute_cost(X, y, theta))
        if i % 100 == 0:
            print(f"Iteration {i:4d} | cost = {cost_history[-1]:.4f}")
    return theta, cost_history


# ---------- 4. Train ----------
theta = np.zeros((2, 1))
alpha = 0.1
iterations = 1000

theta, cost_history = gradient_descent(X, y, theta, alpha, iterations)

print("\nLearned parameters:")
print(f"  theta0 (intercept) = {theta[0, 0]:.4f}   (true value 4)")
print(f"  theta1 (slope)     = {theta[1, 0]:.4f}   (true value 3)")
print(f"  final cost         = {cost_history[-1]:.4f}")

# ---------- 5. Plot ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left: cost going down
axes[0].plot(range(iterations), cost_history, color="tab:blue")
axes[0].set_title("Cost J(theta) vs Iterations")
axes[0].set_xlabel("Iteration")
axes[0].set_ylabel("Cost")
axes[0].grid(True)

# Right: data + fitted line
axes[1].scatter(x, y, s=15, alpha=0.7, label="Data")
x_line = np.array([[0], [2]])
y_line = theta[0, 0] + theta[1, 0] * x_line
axes[1].plot(x_line, y_line, color="tab:red", linewidth=2, label="Fitted line")
axes[1].set_title("Linear Regression Fit")
axes[1].set_xlabel("x")
axes[1].set_ylabel("y")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("cost_plot.png", dpi=120)
print("\nSaved plot to cost_plot.png")
plt.show()
