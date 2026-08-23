"""
Final NLP accuracy report — reads whatever is currently in the DB
(including partially-retried predictions) and reports the closing
accuracy for Phase 2B.
"""
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ingestion"))
from database import SessionLocal, NLPPrediction

session = SessionLocal()

all_preds = session.query(NLPPrediction).all()
total = len(all_preds)

still_failed = [p for p in all_preds if p.reasoning and (
    p.reasoning.startswith("API error") or "Failed to parse" in p.reasoning
)]
evaluated = [p for p in all_preds if p.is_correct is not None and p not in still_failed]

correct = sum(1 for p in evaluated if p.is_correct)

print("=== FINAL Phase 2B NLP Classification Report ===\n")
print(f"Total predictions in DB: {total}")
print(f"Still-failed (API error/parse error, excluded from accuracy): {len(still_failed)}")
print(f"Evaluated (clean, used for accuracy): {len(evaluated)}")
print(f"\nOverall accuracy (on evaluated only): {correct}/{len(evaluated)} = {correct/len(evaluated):.2%}")

for source_type in ["call", "social_post"]:
    subset = [p for p in evaluated if p.source_type == source_type]
    if subset:
        sub_correct = sum(1 for p in subset if p.is_correct)
        print(f"  {source_type}: {sub_correct}/{len(subset)} = {sub_correct/len(subset):.2%}")

print("\nPer disaster type:")
types = set(p.ground_truth_disaster_type for p in evaluated if p.ground_truth_disaster_type)
for dtype in sorted(types):
    subset = [p for p in evaluated if p.ground_truth_disaster_type == dtype]
    sub_correct = sum(1 for p in subset if p.is_correct)
    print(f"  {dtype}: {sub_correct}/{len(subset)} = {sub_correct/len(subset):.2%}")

session.close()