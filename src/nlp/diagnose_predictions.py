"""
Diagnostic script — inspects mismatched predictions to find out WHY
accuracy is low, instead of guessing. Prints sample wrong predictions
per disaster type with the actual text, model's prediction, and reasoning.
"""
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ingestion"))
from database import SessionLocal, NLPPrediction

session = SessionLocal()

print("=" * 70)
print("SAMPLE MISMATCHES FOR WILDFIRE (ground truth = wildfire, wrong prediction)")
print("=" * 70)
mismatches = (
    session.query(NLPPrediction)
    .filter(NLPPrediction.ground_truth_disaster_type == "wildfire")
    .filter(NLPPrediction.is_correct == False)  # noqa: E712
    .limit(8)
    .all()
)
for m in mismatches:
    print(f"\nText: {m.text}")
    print(f"  Predicted: {m.predicted_disaster_type} (confidence={m.confidence})")
    print(f"  Reasoning: {m.reasoning}")

print("\n\n" + "=" * 70)
print("DISTRIBUTION: what does the model predict when ground truth = wildfire?")
print("=" * 70)
from collections import Counter
wildfire_gt = session.query(NLPPrediction).filter(
    NLPPrediction.ground_truth_disaster_type == "wildfire"
).all()
pred_counts = Counter(p.predicted_disaster_type for p in wildfire_gt)
for pred_type, count in pred_counts.most_common():
    print(f"  predicted '{pred_type}': {count} times")

print("\n\n" + "=" * 70)
print("SAMPLE CORRECT PREDICTIONS FOR LANDSLIDE (for comparison)")
print("=" * 70)
correct = (
    session.query(NLPPrediction)
    .filter(NLPPrediction.ground_truth_disaster_type == "landslide")
    .filter(NLPPrediction.is_correct == True)  # noqa: E712
    .limit(5)
    .all()
)
for c in correct:
    print(f"\nText: {c.text}")
    print(f"  Predicted: {c.predicted_disaster_type} (confidence={c.confidence})")

session.close()