"""Demo: train CLV model on synthetic customers and rank by predicted CLV."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from clv import FEATURES, LinearRegressionGD, evaluate, generate_customers, train_test_split  # noqa: E402

customers = generate_customers()
train, test = train_test_split(customers)
model = LinearRegressionGD().fit([c.feature_vector() for c in train],
                                 [c.clv for c in train])
print(f"Train customers: {len(train)}   Test customers: {len(test)}")
print("Test metrics:", evaluate(model, test))
print("Learned feature importance (standardised weights):")
for name, weight in sorted(zip(FEATURES, model.weights), key=lambda p: -abs(p[1])):
    print(f"  {name}: {weight:+.1f}")
print("Top 5 customers by predicted CLV:")
ranked = sorted(test, key=lambda c: -model.predict_one(c.feature_vector()))[:5]
for c in ranked:
    print(f"  {c.customer_id}  predicted={model.predict_one(c.feature_vector()):.0f}  actual={c.clv:.0f}")
