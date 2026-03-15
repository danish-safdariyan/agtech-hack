### Pest Sound Sensor — Smart Acoustic Pest Detection for Apple Orchards

**Tagline:** Turning orchard sound into early pest alerts and measurable cost savings.  
**Hackathon:** Cornell University Digital Ag Hackathon 2026 — **Most Innovative Idea Award**  
**Team:** 404 Bugs Not Found  

---

## Overview

**Pest Sound Sensor** is a low-cost, AI-powered **bioacoustic monitoring system** for early detection of insect pests in apple orchards, with an initial focus on **Halyomorpha halys** (brown marmorated stink bug, BMSB).

The system listens to orchards through distributed microphones, transforms raw audio into informative frequency features, and uses a CNN-based classifier to output a **probability of pest activity**. That signal feeds into decision dashboards and economic models that help farmers **spray only when needed**, reducing pesticide use, protecting yields, and improving profitability.

This project was built in a weekend hackathon and received the **Most Innovative Idea** award at the 2026 Cornell University Digital Agriculture Hackathon for combining:

- **Applied ML** (audio signal processing + CNN classifier)  
- **Domain-specific economics** (spray costs, yield loss, ROI modeling)  
- **Scalable, hardware-aware design** (cheap acoustic nodes + dashboards)  

---

## Problem & Impact

**Domain:** Apple industry, Mid-Atlantic & Northeastern United States  
**Target pest:** *Halyomorpha halys* (BMSB)

- BMSB feeding has been estimated to cause **\$37M** in annual damage to Mid-Atlantic apple crops, with damage rates up to **90%** in some orchards.  
- Roughly **44%** of growers report profit losses from BMSB;  
  - ~**30%** lose \<33% of profits,  
  - **12%** lose 33–66%,  
  - **2%** lose \>67%.  
- Insect pests more broadly reduce global agricultural production by **10–16% pre-harvest**, with more than **\$70B** in crop losses annually.

**Conventional management pain points:**

- Reliance on **calendar-based sprays** and delayed visual scouting  
- High seasonal pest-control costs (in NY-aligned budgets, **\$300–\$400/acre** for insect management in moderate–high pressure years)  
- Significant **labor and fuel** costs for scouting and tractor passes  
- Environmental externalities from broad-spectrum insecticides  

**Key insight:** If growers can **sense pest activity in real time**, they can safely skip unnecessary sprays while preserving yield and quality, driving both **cost savings** and **environmental benefits**.

---

## Solution

Pest Sound Sensor provides a **distributed acoustic sentinel network**:

- **Acoustic hardware nodes** (contact or MEMS microphones + microcontroller / Raspberry Pi) deployed across orchards  
- **On-node signal processing** to derive robust 1024‑dimensional audio embeddings (mel spectrogram or MFCC-based)  
- **CNN classifier** that outputs a pest probability for *H. halys* activity  
- **Farmer & policy dashboards** for alerts, trend visualizations, and decision support  
- **Economic & incentive layer** to quantify return on investment and support adoption via subsidies, insurance discounts, or sustainability premiums  

At the repository level, the core focus is on **audio feature extraction and model inference**, enabling a simple CLI to run pest predictions from a WAV file.

---

## Pitch & Demo

- **Pitch deck:** `bugkaraoke_pitch.pdf` (updated slides from the Cornell Digital Ag Hackathon 2026).  
- **Live demo recording:** embedded below and available as `demo.mp4` in the repo.

<video src="demo.mp4" controls width="640">
  Your browser does not support the video tag. You can download the demo from
  <a href="demo.mp4">demo.mp4</a>.
</video>

These assets are useful for recruiters and reviewers who want a quick, visual understanding of the product vision, technical approach, and business case.

---

## Tech Stack

- **Core language:** Python  
- **ML / Deep Learning:** TensorFlow / Keras  
- **Audio DSP:** Librosa, SciPy  
- **Data representation:**  
  - Mel spectrograms and MFCCs  
  - 1024‑dimensional feature vectors standardized for the classifier  
- **Model artifact:** `pest_classifier.keras` (Keras CNN trained on insect acoustic data, developed in a Kaggle notebook)

**Key modules:**

- `audio_features.py` — waveform → mel/MFCC → 1024‑d embedding  
- `run_inference.py` — loads the Keras model and runs inference on embeddings  
- `predict_from_audio.py` — end‑to‑end pipeline from `.wav` file to pest probability  

---

## How It Works

1. **Field audio capture**  
   - Contact microphone or MEMS mic attached to tree structures or traps  
   - Continuous or duty-cycled recording to balance power and bandwidth  

2. **Signal processing (this repo)**  
   - Normalize and resample audio to a fixed sample rate  
   - Compute **log-mel spectrogram** or **MFCCs**  
   - Resize/time-normalize the time–frequency representation  
   - Flatten to a **1024‑dimensional feature vector** consistent with model training  

3. **Classification (this repo)**  
   - Load `pest_classifier.keras` via `run_inference.py`  
   - Run a forward pass on the 1024‑d vector  
   - Output **pest probability in [0, 1]** and threshold for “pest detected”  

4. **Decision layer (design in docs/slides)**  
   - Aggregate pest probabilities across time and space  
   - Combine with **weather data** and known BMSB phenology to compute risk  
   - Trigger alerts and recommend **spray/no-spray** decisions tied to economic outcomes  

5. **Economic & policy integration**  
   - Compare costs of conventional spraying vs acoustic monitoring  
   - Provide metrics such as **cost per acre**, **sprays avoided**, **ROI per node**, and **reduction in chemical inputs**  
   - Create an auditable data trail enabling **government programs, insurers, and buyers** to fund and reward adoption.

---

## Cost & ROI Snapshot (Illustrative)

Using NY and Mid-Atlantic apple budgets and IPM literature, we constructed a simplified economic model.

**Conventional (per 50-acre orchard):**

- Pheromone traps & lures: ~\$550  
- Manual scouting: ~\$3,300  
- Insecticides (full cover program): ~\$17,500  
- Tractor fuel & operation: ~\$4,500  
- **Total conventional cost:** ~**\$25,850**  

**With acoustic monitoring (Year 1, 50 acres):**

- Acoustic hardware (nodes): ~\$12,500  
- Manager dashboard review: ~\$450  
- Reduced insecticide program (~40% of conventional): ~\$7,000  
- Reduced tractor operations (40% fewer passes): ~\$1,800  
- **Total acoustic-enabled program:** ~**\$21,750**  

**Estimated savings:**

- ~**\$4,100 per season** in this scenario  
- Per-node cost estimated at ~**\$200–250**, with **~25% ROI** (e.g., \$1,000 invested yields \$1,250 in value under these assumptions)

At smaller scale assumptions (e.g., 10 low-cost microphones per acre at \$16 each), farmers can also see substantial **per-acre spray reductions**:

- Conventional additional sprays under BMSB pressure: **6–10 per season**, costing **\$400–\$800/acre**  
- Acoustic monitoring investment: **~\$160/acre** (10 devices × \$16)  
- If sensors safely prevent **3–5 sprays**, savings reach **\$180–\$350/acre per season**.

---

## What’s in This Repository

**Core code:**

- `predict_from_audio.py`  
  - CLI tool: run `python predict_from_audio.py path/to/audio.wav [--mfcc]`  
  - Prints pest probability and a human-readable detection message.  

- `run_inference.py`  
  - Handles **model loading** (`pest_classifier.keras`)  
  - Provides `predict_from_embedding()` and `predict_batch()` for 1024‑d vectors.  

- `audio_features.py`  
  - Implements the signal processing pipeline from raw audio to embeddings.  
  - Supports both **mel spectrogram** and **MFCC**-based feature extraction, with parameters matched to the Kaggle training environment.  

**Documentation & background:**

- `PROJECT.md`  
  - High-level system description: problem, solution, architecture, incentive design, and impact.  

- `README_PEST_MODEL.md`  
  - Practical instructions for **setting up the environment** and using the model and inference scripts.  

- `bugkaraoke_pitch.pdf`  
  - Updated hackathon pitch deck summarizing context, problem, solution, ROI, and scalability.  

- `demo.mp4`  
  - Short product demo video illustrating the acoustic detection workflow and highlighting the hackathon prototype.

Together, these files capture both the **research framing** (problem, solution, economics) and the **engineering implementation** (data pipeline, model inference).

---

## Why This Project Is Interesting for Hiring Managers

**Technical depth:**

- **End-to-end ML pipeline**: data ingestion, feature engineering, model integration, and production-oriented inference scripts.  
- **Audio / time-series domain expertise**: mel spectrograms, MFCCs, and model–feature alignment.  
- Careful attention to **shape, scaling, and deployment constraints** (e.g., 1024‑d standardization, batch vs single inference).

**Product & domain thinking:**

- Clear mapping from **technical signals → economic decisions → ROI**.  
- Integration of **agronomic, economic, and policy literature** to justify thresholds, frequencies, and deployment strategies.  
- Explicit design for **incentive alignment** between farmers, governments, insurers, and supply chains.

**Hackathon execution:**

- Delivered a working prototype, cost model, and pitch deck in a constrained timeframe.  
- Recognized with **Most Innovative Idea** at the Cornell University Digital Ag Hackathon 2026, signaling creativity, execution, and cross-disciplinary collaboration.

---

## Future Directions

Some of the most obvious extensions we scoped (and would be excited to explore further) include:

- **Multi-species models**: extend to multiple insects, integrating species-specific acoustic profiles.  
- **Robustness in noisy environments**: advanced denoising, self-supervised pretraining, and adaptive thresholds.  
- **Federated or edge learning**: on-node adaptation using locally collected audio to improve performance without centralizing raw data.  
- **Integration with climate and phenology data**: joint models that incorporate temperature, humidity, and growth stage.  
- **Insurance and sustainability products**: risk-based pricing for policies and sustainability-linked supply contracts driven by sensor data.

---

## Running the Code (Quick Start)

Assuming `pest_classifier.keras` is present in the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate          # macOS/Linux
pip install -r requirements.txt

# Run a quick sanity check
python run_inference.py

# Run inference on a field recording
python predict_from_audio.py path/to/recording.wav

# If the model was trained on MFCCs:
python predict_from_audio.py path/to/recording.wav --mfcc
```

---

If you want, you can also re-use text from this README directly in your resume or personal site to highlight the project, the award, and your specific role.

