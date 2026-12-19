import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from clv import LinearRegressionGD, evaluate, generate_customers, train_test_split  # noqa: E402


class TestCLV(unittest.TestCase):
    def setUp(self):
        self.customers = generate_customers(200, seed=1)
        train, self.test = train_test_split(self.customers)
        self.model = LinearRegressionGD(epochs=300).fit(
            [c.feature_vector() for c in train], [c.clv for c in train])

    def test_generation_is_deterministic(self):
        again = generate_customers(200, seed=1)
        self.assertEqual(self.customers[0].clv, again[0].clv)

    def test_model_beats_mean_baseline(self):
        metrics = evaluate(self.model, self.test)
        self.assertGreater(metrics["r2"], 0.7)

    def test_frequency_weight_positive_recency_negative(self):
        weights = dict(zip(
            ["recency_days", "frequency", "avg_order_value",
             "tenure_months", "support_tickets"], self.model.weights))
        self.assertGreater(weights["frequency"], 0)
        self.assertLess(weights["recency_days"], 0)


if __name__ == "__main__":
    unittest.main()
