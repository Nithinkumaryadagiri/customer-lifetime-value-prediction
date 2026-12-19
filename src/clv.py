"""Customer Lifetime Value prediction with linear regression from scratch.

Synthetic customers are generated with a known formula plus noise, so the
model can be checked honestly. Features are RFM-style: recency, frequency,
average order value, tenure and support tickets.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

FEATURES = ["recency_days", "frequency", "avg_order_value", "tenure_months", "support_tickets"]


@dataclass
class Customer:
    customer_id: str
    recency_days: float
    frequency: float
    avg_order_value: float
    tenure_months: float
    support_tickets: float
    clv: float = 0.0

    def feature_vector(self) -> list[float]:
        return [getattr(self, name) for name in FEATURES]


def generate_customers(n: int = 400, seed: int = 42) -> list[Customer]:
    """Deterministic synthetic data. True CLV rises with frequency, order
    value and tenure, and falls with recency and support tickets."""
    rng = random.Random(seed)
    customers = []
    for i in range(n):
        recency = rng.uniform(1, 180)
        frequency = rng.uniform(1, 40)
        aov = rng.uniform(10, 200)
        tenure = rng.uniform(1, 60)
        tickets = rng.randint(0, 8)
        clv = (25 * frequency + 4 * aov + 18 * tenure
               - 3 * recency - 60 * tickets + rng.gauss(0, 180))
        customers.append(Customer(f"C{i:04d}", recency, frequency, aov,
                                  tenure, tickets, max(clv, 0.0)))
    return customers


class LinearRegressionGD:
    """Linear regression trained by gradient descent on standardised features."""

    def __init__(self, learning_rate: float = 0.05, epochs: int = 600):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.means: list[float] = []
        self.stds: list[float] = []
        self.weights: list[float] = []
        self.bias = 0.0

    def _standardise(self, rows: list[list[float]]) -> list[list[float]]:
        return [[(x - m) / s for x, m, s in zip(row, self.means, self.stds)]
                for row in rows]

    def fit(self, rows: list[list[float]], targets: list[float]) -> "LinearRegressionGD":
        n, d = len(rows), len(rows[0])
        self.means = [sum(r[j] for r in rows) / n for j in range(d)]
        self.stds = [math.sqrt(sum((r[j] - self.means[j]) ** 2 for r in rows) / n) or 1.0
                     for j in range(d)]
        x = self._standardise(rows)
        self.weights = [0.0] * d
        self.bias = sum(targets) / n
        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for row, y in zip(x, targets):
                error = self.bias + sum(w * v for w, v in zip(self.weights, row)) - y
                for j in range(d):
                    grad_w[j] += 2 * error * row[j] / n
                grad_b += 2 * error / n
            self.weights = [w - self.learning_rate * g
                            for w, g in zip(self.weights, grad_w)]
            self.bias -= self.learning_rate * grad_b
        return self

    def predict_one(self, row: list[float]) -> float:
        scaled = [(x - m) / s for x, m, s in zip(row, self.means, self.stds)]
        return self.bias + sum(w * v for w, v in zip(self.weights, scaled))


def train_test_split(customers: list[Customer], test_ratio: float = 0.25,
                     seed: int = 7) -> tuple[list[Customer], list[Customer]]:
    shuffled = customers[:]
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * (1 - test_ratio))
    return shuffled[:cut], shuffled[cut:]


def evaluate(model: LinearRegressionGD, customers: list[Customer]) -> dict:
    actual = [c.clv for c in customers]
    predicted = [model.predict_one(c.feature_vector()) for c in customers]
    mae = sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual)
    mean_y = sum(actual) / len(actual)
    ss_res = sum((a - p) ** 2 for a, p in zip(actual, predicted))
    ss_tot = sum((a - mean_y) ** 2 for a in actual)
    return {"mae": round(mae, 2), "r2": round(1 - ss_res / ss_tot, 4)}
