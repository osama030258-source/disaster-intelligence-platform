"""
Runs the Groq zero-shot classifier on every emergency call transcript and
social media post in the database, stores predictions in nlp_predictions,
and reports accuracy against the ground-truth disaster_type linked via
event_id.

Run this after load_data.py has populated the main tables.
"""
import os
import sys
import time
import uuid

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ingestion"))

from text_classifier import classify_text
from database import (
    SessionLocal, init_db,
    EmergencyCall, SocialMediaPost, DisasterEvent, NLPPrediction,
)

# small delay between API calls to stay comfortably within Groq rate limits
REQUEST_DELAY_SECONDS = 0.3


def _ground_truth_for_event(session, event_id):
    if not event_id:
        return None
    event = session.query(DisasterEvent).filter(DisasterEvent.event_id == event_id).first()
    return event.disaster_type if event else None


def classify_emergency_calls(session):
    calls = session.query(EmergencyCall).filter(EmergencyCall.is_noise == False).all()  # noqa: E712
    print(f"Classifying {len(calls)} emergency calls...")

    predictions = []
    for i, call in enumerate(calls, 1):
        result = classify_text(call.transcript_summary)
        ground_truth = _ground_truth_for_event(session, call.event_id)

        predictions.append(NLPPrediction(
            prediction_id=str(uuid.uuid4()),
            source_type="call",
            source_id=call.call_id,
            event_id=call.event_id,
            text=call.transcript_summary,
            predicted_disaster_type=result["disaster_type"],
            ground_truth_disaster_type=ground_truth,
            urgency_level=result["urgency_level"],
            confidence=result["confidence"],
            reasoning=result["reasoning"],
            is_correct=(result["disaster_type"] == ground_truth) if ground_truth else None,
        ))

        if i % 25 == 0:
            print(f"  ...{i}/{len(calls)} calls processed")
        time.sleep(REQUEST_DELAY_SECONDS)

    session.bulk_save_objects(predictions)
    session.commit()
    print(f"  -> saved {len(predictions)} call predictions")
    return predictions


def classify_social_posts(session):
    posts = session.query(SocialMediaPost).filter(SocialMediaPost.is_noise == False).all()  # noqa: E712
    print(f"Classifying {len(posts)} social media posts...")

    predictions = []
    for i, post in enumerate(posts, 1):
        result = classify_text(post.text)
        ground_truth = _ground_truth_for_event(session, post.event_id)

        predictions.append(NLPPrediction(
            prediction_id=str(uuid.uuid4()),
            source_type="social_post",
            source_id=post.post_id,
            event_id=post.event_id,
            text=post.text,
            predicted_disaster_type=result["disaster_type"],
            ground_truth_disaster_type=ground_truth,
            urgency_level=result["urgency_level"],
            confidence=result["confidence"],
            reasoning=result["reasoning"],
            is_correct=(result["disaster_type"] == ground_truth) if ground_truth else None,
        ))

        if i % 25 == 0:
            print(f"  ...{i}/{len(posts)} posts processed")
        time.sleep(REQUEST_DELAY_SECONDS)

    session.bulk_save_objects(predictions)
    session.commit()
    print(f"  -> saved {len(predictions)} social post predictions")
    return predictions


def print_accuracy_report(session):
    evaluated = session.query(NLPPrediction).filter(NLPPrediction.is_correct.isnot(None)).all()
    if not evaluated:
        print("No evaluated predictions found (all ground truths were None).")
        return

    correct = sum(1 for p in evaluated if p.is_correct)
    total = len(evaluated)
    print(f"\n=== NLP Classification Accuracy ===")
    print(f"Overall: {correct}/{total} = {correct/total:.2%}")

    # per source type
    for source_type in ["call", "social_post"]:
        subset = [p for p in evaluated if p.source_type == source_type]
        if subset:
            sub_correct = sum(1 for p in subset if p.is_correct)
            print(f"  {source_type}: {sub_correct}/{len(subset)} = {sub_correct/len(subset):.2%}")

    # per disaster type
    print("\nPer disaster type:")
    types = set(p.ground_truth_disaster_type for p in evaluated)
    for dtype in sorted(types):
        subset = [p for p in evaluated if p.ground_truth_disaster_type == dtype]
        sub_correct = sum(1 for p in subset if p.is_correct)
        print(f"  {dtype}: {sub_correct}/{len(subset)} = {sub_correct/len(subset):.2%}")


def main():
    init_db()  # ensures nlp_predictions table exists
    session = SessionLocal()

    # clear old predictions so re-running doesn't duplicate
    session.query(NLPPrediction).delete()
    session.commit()

    classify_emergency_calls(session)
    classify_social_posts(session)
    print_accuracy_report(session)

    session.close()
    print("\nDone. Predictions saved to nlp_predictions table in disaster_platform.db")


if __name__ == "__main__":
    main()