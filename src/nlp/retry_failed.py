"""
Retries only the predictions that failed due to API/connection errors,
instead of re-running the entire batch. Much faster and cheaper.
"""
import os
import sys
import time

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ingestion"))

from text_classifier import classify_text
from database import SessionLocal, NLPPrediction

REQUEST_DELAY_SECONDS = 1.0  # slower this time to avoid connection errors


def main():
    session = SessionLocal()

    failed = session.query(NLPPrediction).filter(
        NLPPrediction.reasoning.like("API error%")
        | (NLPPrediction.reasoning == "Failed to parse model output as JSON")
    ).all()

    print(f"Found {len(failed)} failed predictions to retry")

    fixed_count = 0
    for i, pred in enumerate(failed, 1):
        result = classify_text(pred.text)

        pred.predicted_disaster_type = result["disaster_type"]
        pred.urgency_level = result["urgency_level"]
        pred.confidence = result["confidence"]
        pred.reasoning = result["reasoning"]

        if pred.ground_truth_disaster_type:
            pred.is_correct = (result["disaster_type"] == pred.ground_truth_disaster_type)

        if not result["reasoning"].startswith("API error") and "Failed to parse" not in result["reasoning"]:
            fixed_count += 1

        if i % 25 == 0:
            print(f"  ...{i}/{len(failed)} retried ({fixed_count} succeeded so far)")
            session.commit()

        time.sleep(REQUEST_DELAY_SECONDS)

    session.commit()
    print(f"\nRetried {len(failed)} predictions, {fixed_count} succeeded this time")

    evaluated = session.query(NLPPrediction).filter(NLPPrediction.is_correct.isnot(None)).all()
    correct = sum(1 for p in evaluated if p.is_correct)
    total = len(evaluated)
    print(f"\n=== Updated NLP Classification Accuracy ===")
    print(f"Overall: {correct}/{total} = {correct/total:.2%}")

    for source_type in ["call", "social_post"]:
        subset = [p for p in evaluated if p.source_type == source_type]
        if subset:
            sub_correct = sum(1 for p in subset if p.is_correct)
            print(f"  {source_type}: {sub_correct}/{len(subset)} = {sub_correct/len(subset):.2%}")

    print("\nPer disaster type:")
    types = set(p.ground_truth_disaster_type for p in evaluated)
    for dtype in sorted(types):
        subset = [p for p in evaluated if p.ground_truth_disaster_type == dtype]
        sub_correct = sum(1 for p in subset if p.is_correct)
        print(f"  {dtype}: {sub_correct}/{len(subset)} = {sub_correct/len(subset):.2%}")

    session.close()


if __name__ == "__main__":
    main()