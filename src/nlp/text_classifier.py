"""
Zero-shot disaster classification for text sources (emergency call
transcripts and social media posts) using Groq.
"""

import os
import json
import time

from dotenv import load_dotenv
from groq import Groq


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

_ENV_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    ".env"
)

load_dotenv(_ENV_PATH)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not found. Check that .env exists in the project root "
        "and contains GROQ_API_KEY=... (no quotes, no BOM encoding)."
    )


# ============================================================
# GROQ CLIENT
# ============================================================

client = Groq(api_key=GROQ_API_KEY)

MODEL = "openai/gpt-oss-120b"


# ============================================================
# DISASTER TYPES
# ============================================================

DISASTER_TYPES = [
    "flood",
    "earthquake",
    "wildfire",
    "building_collapse",
    "landslide",
    "road_accident",
    "chemical_leak",
    "none",
]


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = f"""
You are a disaster classification system for an emergency response platform.

Given a short piece of text (an emergency call transcript summary or a social media post),
classify it into exactly one disaster type and an urgency level.

Valid disaster_type values: {", ".join(DISASTER_TYPES)}

Use "none" only if the text describes no emergency or disaster at all.

Valid urgency_level values:
low, moderate, high, critical

Respond with ONLY a JSON object.
Do not use markdown.
Do not add a preamble.
Do not add an explanation outside the JSON.

Use this exact structure:

{{
  "disaster_type": "<one of the valid values>",
  "urgency_level": "<one of the valid values>",
  "confidence": <float between 0 and 1>,
  "reasoning": "<one short sentence>"
}}
"""


# ============================================================
# CLASSIFY TEXT
# ============================================================

def classify_text(text: str, max_retries: int = 5) -> dict:
    """
    Classifies a single piece of text. Returns a dict with disaster_type,
    urgency_level, confidence, and reasoning. Falls back to a safe default
    on repeated API failure so batch jobs don't crash on one bad call.
    """

    for attempt in range(max_retries):

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": text
                    },
                ],
                temperature=0,
                max_tokens=200,
            )

            raw = response.choices[0].message.content.strip()

            # Strip accidental markdown fences if the model adds them
            if raw.startswith("```"):
                raw = raw.strip("`")

                if raw.startswith("json"):
                    raw = raw[4:]

                raw = raw.strip()

            # Convert JSON response into Python dictionary
            parsed = json.loads(raw)

            # Validate disaster type
            if parsed.get("disaster_type") not in DISASTER_TYPES:
                parsed["disaster_type"] = "none"

            # Validate urgency level
            if parsed.get("urgency_level") not in [
                "low",
                "moderate",
                "high",
                "critical"
            ]:
                parsed["urgency_level"] = "low"

            # Return validated result
            return {
                "disaster_type": parsed["disaster_type"],
                "urgency_level": parsed["urgency_level"],
                "confidence": float(
                    parsed.get("confidence", 0.5)
                ),
                "reasoning": parsed.get(
                    "reasoning",
                    ""
                ),
            }

        except json.JSONDecodeError:

            if attempt == max_retries - 1:

                return {
                    "disaster_type": "none",
                    "urgency_level": "low",
                    "confidence": 0.0,
                    "reasoning": (
                        "Failed to parse model output as JSON"
                    ),
                }

            # Short wait for invalid JSON response
            time.sleep(2)

        except Exception as e:

            # Connection errors and rate limits need longer backoff
            if attempt == max_retries - 1:

                return {
                    "disaster_type": "none",
                    "urgency_level": "low",
                    "confidence": 0.0,
                    "reasoning": (
                        f"API error: {str(e)[:100]}"
                    ),
                }

            # Exponential backoff:
            # 3s, 6s, 12s, 24s, capped at 30s
            wait_time = min(
                3 * (2 ** attempt),
                30
            )

            time.sleep(wait_time)


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":

    samples = [
        "Water level rising fast in Karachi, please help #flood",

        "Beautiful sunset today in Lahore",

        "Felt strong tremors in Peshawar just now #earthquake",
    ]

    for s in samples:

        result = classify_text(s)

        print(f"Text: {s}")

        print(f"  -> {result}\n")