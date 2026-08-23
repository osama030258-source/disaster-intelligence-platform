# 🛰️ AI-024 — Autonomous Emergency Response & Disaster Intelligence Platform

**Ezitech Engineering Framework — Industry AI Case Study (AI-024)**
Solo-scoped implementation of an enterprise-scale disaster intelligence system for the National Emergency Management Authority use case.

---

## Overview

Natural disasters generate massive, disconnected streams of data — emergency calls, IoT sensors, weather feeds, social media, and satellite imagery. This platform ingests, correlates, and acts on that data end-to-end: from raw multi-source signals to AI-driven severity scoring, optimal resource allocation, and a live command-center dashboard for human decision-makers.

Built as a solo 7-phase implementation, each phase mirrors a stage a real emergency-response AI system would need — with a deliberate focus on **explainability, honest data validation, and production-realistic engineering judgment** over black-box complexity.

---

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌───────────────────┐
│   Phase 1        │     │   Phase 2A/2B     │     │   Phase 3          │
│ Multi-Source     │────▶│ Detection Engine  │────▶│ Severity           │
│ Data Ingestion    │     │ (CV + NLP)        │     │ Assessment Engine  │
└─────────────────┘     └──────────────────┘     └────────┬───────────┘
                                                             │
┌─────────────────┐     ┌──────────────────┐     ┌────────▼───────────┐
│   Phase 7         │◀────│   Phase 6         │◀────│   Phase 4           │
│ Command Center     │     │ Situation Intel   │     │ Resource            │
│                    │     │ Dashboard         │     │ Optimization Engine │
└─────────────────┘     └──────────────────┘     └────────┬───────────┘
                                                             │
                                                    ┌────────▼───────────┐
                                                    │   Phase 5           │
                                                    │ Prediction Engine    │
                                                    │ (heuristic, R²-      │
                                                    │  validated)          │
                                                    └─────────────────────┘
```

All phases share a single SQLite database (`disaster_platform.db`), acting as the shared source of truth across ingestion, detection, scoring, allocation, prediction, and the dashboard/command layer.

---

## Phase-by-Phase Breakdown

### Phase 1 — Multi-Source Data Ingestion
- Synthetic ground-truth event generator: **44 disaster events** (flood, earthquake, wildfire, landslide, building collapse, road accident, chemical leak) across 10 Pakistani cities
- 5 correlated data simulators: emergency calls, IoT flood/seismic sensors, weather stations, social media, GPS/traffic — each generates realistic signal correlated to active events, plus background noise
- FastAPI ingestion layer with 9 REST endpoints, SQLAlchemy + SQLite

### Phase 2A — Computer Vision Disaster Detection
- ResNet18 transfer learning (2-phase: frozen backbone → fine-tuned), trained on Kaggle T4
- Dataset: Cyclone/Earthquake/Flood/Wildfire image classification (4,428 images)
- **96% test accuracy**, live `/detect/image` FastAPI endpoint

### Phase 2B — NLP Disaster Classification
- Zero-shot classification via Groq (`openai/gpt-oss-120b`) on emergency call transcripts and social media posts
- Deliberately zero-shot rather than trained: synthetic template text would cause a trained classifier to memorize templates rather than generalize
- **92.87% accuracy** on cleanly-processed predictions; documented API-reliability limitation on full-dataset coverage (see Engineering Notes)

### Phase 3 — AI Severity Assessment Engine
- Rule-based weighted scoring (severity, population impact, infrastructure damage, resource requirement, confidence score) as the **auditable source of truth**
- XGBoost + SHAP used purely as a *surrogate explainability layer* — not the actual decision-maker, by design, for a public-safety-appropriate audit trail
- City-tier profiles (population, density, infrastructure quality, hospital capacity) drive realistic geographic weighting

### Phase 4 — Resource Optimization Engine
- Synthetic resource fleet (271 units: ambulances, fire units, rescue teams, helicopters, medical teams) and hospital capacity simulator (57 hospitals), both scaled by city density/capacity tiers
- Haversine distance + traffic-congestion-aware ETA estimation
- **Linear programming (PuLP/CBC)** globally-optimal allocation — maximizes total utility subject to per-unit-once and per-event-requirement-cap constraints
- 204/271 units optimally assigned across all 44 events in the test run; ranked hospital recommendations per event

### Phase 5 — Prediction Engine
- **Statistically validated before building**: linear-regression trend analysis on sensor/traffic time series showed near-zero R² (flood sensors: mean R²=0.016; traffic: R²=0.080) — confirming no genuine time-trend exists in the underlying data
- Rather than fitting statistical models to noise, pivoted to **explainable heuristic formulas** for all 6 prediction targets (flood expansion, fire spread, traffic outlook, shelter occupancy, hospital overload, rescue completion time) — consistent with Phase 3's audit-first philosophy

### Phase 6 — Situation Intelligence Dashboard
- Streamlit command-center UI, dark navy + amber theme
- National risk map (dark-tile Folium map, severity-coded markers), live incident feed, resource/hospital status panels, prediction browser

### Phase 7 — Command Center
- Incident timeline (auto-assembled from every phase's timestamped data)
- Emergency broadcast composer, inter-agency messaging log
- Manual resource assignment with **conflict detection** (warns if a unit is already committed to a different event)
- Full decision audit trail

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend / API | Python 3.12, FastAPI, SQLAlchemy, SQLite |
| Computer Vision | PyTorch, ResNet18, torchvision (trained on Kaggle T4) |
| NLP | Groq API (`openai/gpt-oss-120b`), zero-shot structured JSON classification |
| Severity Scoring | Rule-based engine, XGBoost, SHAP |
| Optimization | PuLP (CBC solver), Haversine geospatial distance |
| Dashboard | Streamlit, Folium, Plotly |
| Data | pandas, Faker (synthetic generation) |

---

## Setup

```bash
git clone <this-repo>
cd Disaster_Intelligence_Platform
python -m venv venv
venv\Scripts\Activate.ps1        # Windows
pip install -r requirements.txt
```

Create a `.env` file in the project root:
```
GROQ_API_KEY=your_key_here
```

### Regenerate the dataset & database
```bash
cd src/simulators
python generate_all.py

cd ../ingestion
python load_data.py

cd ../resources
python resource_pool.py
python hospital_capacity.py

cd ../severity
python severity_db.py

cd ../resources
python allocation_engine.py

cd ../prediction
python heuristic_predictions.py
```

### Download the trained CV model
The ResNet18 weights (`disaster_cv_classifier.pth`) aren't committed to this repo (binary size). Retrain via the Kaggle notebook in `notebooks/` (dataset: `rupakroy/cyclone-wildfire-flood-earthquake-database`), or contact for the pre-trained weights.

### Run the API
```bash
cd src/ingestion
uvicorn api:app --reload --port 8000
# docs at http://127.0.0.1:8000/docs
```

### Run the Dashboard
```bash
cd src/dashboard
streamlit run app.py
```

---

## Engineering Notes — Things I Caught

A few issues surfaced and fixed during the build, documented here because catching them mattered more than the initial code:

- **NLP batch failures were network-side, not model-side.** An initial 25% accuracy run turned out to be ~880 API connection errors misclassified as model errors. Diagnosed via sample inspection, fixed with better retry/backoff — clean accuracy is 92.87%.
- **Prediction Engine: validated before building.** Ran trend-fit R² analysis on sensor/traffic time series *before* choosing a forecasting approach. Found no genuine time-trend (R²≈0.02–0.08) and pivoted to heuristic formulas rather than fitting statistical noise and presenting it as a forecast.
- **NaN-truthy trap.** A `value or default` pattern silently treated `NaN` as truthy, mislabeling low-data events as "critical" instead of flagging them as low-confidence. Fixed to explicit `pd.isna()` checks.
- **Hospital overload saturation bug.** An early version of the overload formula routed an entire city's casualty estimate onto a single hospital instead of distributing across the city's hospital count.
- **UUID truncation collisions** on high-volume simulated tables (46K+ IoT readings) — switched from 8-char to full UUIDs.

---

## Project Structure

```
Disaster_Intelligence_Platform/
├── src/
│   ├── simulators/       # Phase 1: synthetic data generation
│   ├── ingestion/         # Phase 1: DB models + FastAPI
│   ├── detection/          # Phase 2A: CV inference
│   ├── nlp/                # Phase 2B: NLP classification
│   ├── severity/            # Phase 3: severity scoring + explainability
│   ├── resources/            # Phase 4: allocation engine
│   ├── prediction/            # Phase 5: heuristic predictions
│   ├── dashboard/              # Phase 6: Streamlit UI
│   └── command_center/          # Phase 7: command layer
├── data/raw/                       # generated CSVs (gitignored)
├── models/                          # trained weights (gitignored)
└── notebooks/                        # Kaggle training notebook
```

---

## Author

**Osama Khan** — BSCS (AI), University of Technology Nowshera
[GitHub](https://github.com/osama030258-source)