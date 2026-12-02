# ♻️ AutoSort AI: Automated Waste Sorting System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Pytest-45%20Passing-success?logo=pytest&logoColor=white)](https://github.com/MALIBALAJI95/EdgeLoop/actions)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](https://github.com/MALIBALAJI95/EdgeLoop/actions)

**AutoSort AI** (powered by the **EdgeLoop** edge-to-cloud engine) is an open-source, automated waste sorting system for recycling facilities, reverse vending machines (RVMs), and smart sorting kiosks.

Built with **PyTorch (`SSDLite320` + `MobileNetV2`)**, **OpenCV**, **FastAPI**, **Streamlit**, and **SQLite WAL**, it combines real-time multi-object localization, optical & geometric material disambiguation, spatial IoU tracking, drift detection, human-in-the-loop active retraining, and statistical champion/challenger model governance in one self-contained stack.

---

## 📋 Table of Contents

- [Key Capabilities](#-key-capabilities)
- [End-to-End Closed-Loop Flow](#-end-to-end-closed-loop-flow)
- [Waste Categories & Bin Routing](#-waste-categories--bin-routing)
- [Quickstart (Local Setup)](#-quickstart-local-setup)
- [Running with Docker](#-running-with-docker)
- [Using the 5-Tab Kiosk Dashboard](#-using-the-5-tab-kiosk-dashboard)
- [FastAPI REST Endpoints](#-fastapi-rest-endpoints)
- [Configuration & Customization](#-configuration--customization)
- [Verified Holdout Benchmarks](#-verified-holdout-benchmarks)
- [Repository Structure](#-repository-structure)
- [Documentation & Contributing](#-documentation--contributing)
- [License & Ethics](#-license--ethics)

---

## 🌟 Key Capabilities

1. **Two-Stage Edge Inference (`SSDLite320` + `MobileNetV2` Champion)**:
   - **Stage 1 (Localizer)**: PyTorch SSDLite320 (MobileNetV3 backbone) proposes candidate bounding boxes across the full visible scene with foreground contour fallback for unbranded items.
   - **Stage 2 (Material Classifier + Optical/Geometric Verification)**: MobileNetV2 classifies crops across 7 core categories (plus custom user-registered classes), reinforced with computer vision checks:
     - **Bottle/Thermos vs. Electronics Guard**: Inspects circular/elliptical rims and cylindrical aspect ratios (`analyze_container_geometry`) so bottles and insulated metal flasks are never mislabeled as remotes or phones.
     - **Optical Transparency & Cardboard Verification**: Measures specular highlights and lower-body light transmission (`analyze_optical_properties`) alongside kraft-brown color checks to separate transparent glass jars/bottles from opaque cardboard boxes.
     - **Non-Living Foreground Focus**: Excludes human beings, faces, low-confidence clothing artifacts, and upper-corner wall decor while still detecting items held in a person's hand.

2. **3 Unified Camera & Input Modes**:
   - **Mode 1 — Terminal Live HD Stream**: Runs native webcam capture (`scripts/live_camera.py` at 1280x720) and streams live frames, anti-overlap bounding boxes, and bin assignments to the Streamlit dashboard in real time.
   - **Mode 2 — Browser Camera & Snapshot**: Direct in-browser webcam capture (`st.camera_input`).
   - **Mode 3 — Multi-Image Batch Inspection**: Upload one or multiple images at once for batch sorting inspection.

3. **Spatial IoU Tracking (`StreamObjectTracker`)**:
   - Tracks objects across frames so each physical item is counted and logged **once** after stable confirmation hits (`min_hits_to_confirm`), eliminating duplicate queue spam.
   - Prioritizes foreground objects closest to the camera (largest bounding area) for robotic/bin routing.

4. **Drift Monitoring & Selective Active Learning**:
   - Extracts image telemetry features (brightness, contrast, edge strength, high-frequency stats) and runs Kolmogorov-Smirnov (`KS`) drift checks against the clean baseline distribution.
   - Buffers uncertain, drifting, or operator-flagged (`SPACE` in live camera / **Stop & Review** in UI) snapshots into a persistent SQLite WAL review queue.

5. **Dynamic Edge Vocabulary & Governance Gates**:
   - Register novel waste classes (e.g., Tetra Paks, bioplastics, coffee pods) at runtime via `configs/class_mapping.json` without wiping existing baseline knowledge.
   - Candidate fine-tuning uses leak-free group stratified splits + replay exemplars and is guarded by a **statistical promotion gate** (holdout Macro-F1 must improve without regressions before atomically replacing `artifacts/champion/mobilenetv2_champion.pth`).

---

## 🔄 End-to-End Closed-Loop Flow

```text
  [1. Camera / Image Input] ──(Mode 1: live_camera.py | Mode 2: Browser | Mode 3: Upload / POST /infer)
              │
              ▼
  [2. Two-Stage Detection]  ── SSDLite320 Localizer + Spatial IoU Tracker + Human/Wall Decor Filtering
              │
              ▼
  [3. Material & Bin Routing] ─ MobileNetV2 Champion + Geometry & Optical Transparency Verification
              │
              ├──► Confident Item ──► Real-time Bin Recommendation & Telemetry Log (SQLite WAL)
              │
              └──► Uncertain / Drift / Flagged (SPACE or Stop & Review)
                          │
                          ▼
             [4. Human Review Queue] ── Operator verifies, corrects label, registers custom class, or prunes noise
                          │
                          ▼
             [5. Leak-Free Retraining] ─ Group-stratified MobileNetV2 fine-tuning + replay exemplars
                          │
                          ▼
             [6. Governance Gate & Deploy] ─ Holdout Macro-F1 & regression check ─► Atomic Champion Swap + CI/CD
```

---

## 🗂️ Waste Categories & Bin Routing

| Waste Class | Typical Items | Target Recycling Bin | Bin Code |
| :--- | :--- | :--- | :--- |
| **`plastic`** | Plastic bottles, drink cups, containers, stationery | Yellow Bin (Plastics) | `PLASTIC_YELLOW` |
| **`metal`** | Aluminum cans, tin cans, stainless steel bottles/thermoses, foil | Grey/Yellow Bin (Metals) | `METAL_GREY` |
| **`paper`** | Office paper, newspapers, books, paper bags, paper cups | Blue Bin (Paper & Books) | `PAPER_BLUE` |
| **`glass`** | Transparent glass bottles, food jars, glassware | Green Bin (Glass) | `GLASS_GREEN` |
| **`cardboard`** | Corrugated brown boxes, carton packaging | Brown/Blue Bin (Cardboard) | `CARDBOARD_BROWN` |
| **`electronic_waste`** | Mobile phones, laptops, remotes, mice, keyboards, chargers | Red/Orange Bin (E-Waste & Electronics) | `EWASTE_RED` |
| **`trash`** | Organic food scraps, composite soiled refuse | Black Bin (General Refuse) | `TRASH_BLACK` |

Additional custom categories can be added dynamically through the **Human Review & Active Learning** tab or [configs/class_mapping.json](configs/class_mapping.json).

---

## 🚀 Quickstart (Local Setup)

### Prerequisites
- Python **3.11** or **3.12**
- macOS (Apple Silicon `MPS` or Intel), Linux (Ubuntu 22.04+ with `libgl1` and `libglib2.0-0`), or Windows (WSL2)
- Optional: Webcam for live camera streaming

### 1. Clone & Install
```bash
# Clone the repository
git clone https://github.com/MALIBALAJI95/EdgeLoop.git
cd EdgeLoop

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install Python dependencies and the edgeloop package in editable mode
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

*(Optional) Copy [.env.example](.env.example) to `.env` to override default ports, compute device (`auto`, `cpu`, `mps`, `cuda`), or API tokens.*

### 2. Verify Installation (Tests & Smoke Suite)
```bash
# Run the 45 automated unit & integration tests
pytest tests/ -v

# Run the 7-stage end-to-end pipeline smoke test (registry, inference, drift, governance)
bash scripts/smoke_test.sh
```

### 3. Run AutoSort AI (Recommended One-Command Launcher)
Start both the **FastAPI Backend** (`http://127.0.0.1:8000`) and the **Streamlit Dashboard** (`http://localhost:8501`) with a single command:

```bash
python start.py
```
*(Or on macOS/Linux using the shell launcher: `bash scripts/start.sh`)*

Alternatively, run each service in separate terminals:
```bash
# Terminal 1: FastAPI REST service
uvicorn edgeloop.api.app:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Dashboard
streamlit run dashboard/app.py --server.port 8501

# Terminal 3 (Optional): Native Live AI Webcam Stream (syncs to Mode 1 in Dashboard)
python scripts/live_camera.py
```

**Live Camera Keyboard Controls**:
- `SPACE`: Flag the active detection snapshot into the persistent Human Review queue.
- `Q`: Stop the live camera stream.

---

## 🐳 Running with Docker

Launch both the API (`:8000`) and Dashboard (`:8501`) via Docker Compose:

```bash
docker compose up --build
```
- Dashboard UI: `http://localhost:8501`
- FastAPI Swagger Docs: `http://localhost:8000/docs`

*(Note: Container execution runs browser snapshot/upload modes and REST inference on CPU; for native webcam capture via OpenCV on macOS/desktop, use `python scripts/live_camera.py` locally.)*

---

## 🖥️ Using the 5-Tab Kiosk Dashboard

Open `http://localhost:8501`:

1. **🚀 Overview & Quickstart**: Problem statement, system architecture summary, live KPIs, and quick navigation shortcuts.
2. **🎯 Live Detection & Sorting**: Switch between **Mode 1** (Terminal Live Sync), **Mode 2** (Browser Webcam Snapshot), and **Mode 3** (Multi-Image Batch Upload); inspect closest object routing and click **Stop & Review** to buffer items for audit.
3. **👥 Human Review & Active Learning**: Audit pending uncertain/flagged items, correct labels, add custom classes, delete noisy records, launch **1-Click Candidate Retraining**, and inspect champion vs. candidate governance metrics.
4. **📊 Model Performance**: Explore empirical holdout accuracy, Macro-F1, per-class metrics, 6x6 confusion matrix, and training curves.
5. **🚢 Deployment & CI/CD Status**: Inspect active champion status, FastAPI health (`200 OK`), local deployment commit actions, and live GitHub Actions CI/CD workflow telemetry.

---

## ⚡ FastAPI REST Endpoints

Interactive docs are available at `http://127.0.0.1:8000/docs`:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness health probe (`200 OK`) |
| `GET` | `/readiness` | Readiness probe verifying loaded champion model weights |
| `POST` | `/infer` | Run material inference on an uploaded image |
| `POST` | `/infer/path` | Run material inference on a local image file path |
| `GET` | `/history` | Retrieve recent logged inferences and confidence/entropy telemetry |
| `GET` | `/drift/status` | View Kolmogorov-Smirnov sensor drift status across image features |
| `GET` | `/registry/models` | List baseline, candidate, and champion checkpoints in the registry |
| `POST` | `/registry/promote` | Promote an approved candidate checkpoint to champion |
| `POST` | `/registry/rollback` | Roll back the champion to a previous verified checkpoint |

---

## ⚙️ Configuration & Customization

- **[configs/config.yaml](configs/config.yaml)**: Controls model checkpoint paths, SQLite registry path (`artifacts/registry/edgeloop.db`), drift KS thresholds (`ks_p_value_threshold`), selection strategies (`unique_aware`, `uncertainty`, `drift_aware`, `random`), and governance promotion rules (`min_macro_f1_improvement`, `max_per_class_f1_drop`).
- **[configs/class_mapping.json](configs/class_mapping.json)**: Persists active class-to-index mappings (updated automatically when new classes are registered).
- **[.env.example](.env.example)**: Environment variable template for host, ports, paths, `EDGELOOP_DEVICE`, and `EDGELOOP_API_TOKEN`.

---

## 📊 Verified Holdout Benchmarks

Baseline `MobileNetV2` benchmark evaluated on **506** clean holdout test images:

| Class | Baseline Holdout F1 | Target Recycling Bin |
| :--- | :---: | :--- |
| **Cardboard** | **0.9231** | Brown/Blue Bin (Cardboard) |
| **Glass** | **0.8485** | Green Bin (Glass) |
| **Metal** | **0.8205** | Grey/Yellow Bin (Metals) |
| **Paper** | **0.8182** | Blue Bin (Paper & Books) |
| **Plastic** | **0.7568** | Yellow Bin (Plastics) |
| **Trash** | **0.7660** | Black Bin (General Refuse) |

- **Overall Baseline Holdout Accuracy**: **91.30%** | **Macro-F1**: **0.8943**
- Continuous edge fine-tuning supports the 7 core categories above (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `electronic_waste`, `trash`) plus dynamic user-registered classes.

---

## 📁 Repository Structure

```text
EdgeLoop/
├── .github/workflows/ci_cd.yml   # GitHub Actions CI/CD (45-test suite, governance & API health checks)
├── .env.example                  # Environment configuration template
├── CONTRIBUTING.md               # Contributor setup & PR checklist
├── Dockerfile                    # Container build definition
├── LICENSE                       # MIT License
├── docker-compose.yml            # Multi-service API + Dashboard stack
├── pyproject.toml                # Package metadata & dependencies
├── requirements.txt              # Pinned minimum Python dependencies
├── start.py                      # Cross-platform single-command Python launcher
├── artifacts/
│   ├── champion/                 # Active champion weights (mobilenetv2_champion.pth)
│   ├── candidates/               # Retrained fine-tuned candidate checkpoints
│   └── registry/                 # SQLite WAL database created at runtime (edgeloop.db)
├── configs/
│   ├── config.yaml               # Thresholds, drift windows, and governance gates
│   └── class_mapping.json        # Dynamic waste classes and index mappings
├── dashboard/
│   └── app.py                    # Streamlit 5-tab interactive kiosk dashboard
├── data/
│   ├── demo_samples/             # Built-in sample fixtures across waste categories
│   ├── incoming/                 # Flagged snapshots queued for human audit
│   ├── live_stream/              # Real-time bridge for Terminal Live Camera sync
│   └── reviewed/                 # Operator-verified training images
├── docs/                         # Hardware, Apple Silicon MPS, and reproducibility guides
├── notebooks/                    # Kaggle research & experimentation notebooks
├── reports/                      # Model cards, limitations, and evaluation reports
├── research/                     # Baseline model, test manifest, and holdout corruption sets
├── scripts/
│   ├── check_logs.py             # Inspect recent inference & drift database telemetry
│   ├── compare_selection_policies.py # Benchmark active-learning upload strategies
│   ├── live_camera.py            # Widescreen HD live webcam AI sorter + dashboard sync
│   ├── run_inference.py          # Single-image CLI inference tool
│   ├── smoke_test.sh             # 7-step automated pipeline smoke test
│   ├── start.sh                  # macOS/Linux unified launcher script
│   └── train_candidate.py        # Headless candidate fine-tuning CLI script
├── src/edgeloop/
│   ├── api/                      # FastAPI application, auth, schemas, and routes
│   ├── common/                   # Config loader, SQLite WAL DB, dynamic class registry
│   ├── drift/                    # Feature extractor & Kolmogorov-Smirnov drift monitor
│   ├── inference/                # Two-stage detector, geometry/optics verification, IoU tracker
│   ├── registry/                 # Model registry, promotion gate, and rollback manager
│   ├── review/                   # Human review queue & dataset provenance export
│   ├── selection/                # Uncertainty, drift-aware, and unique-aware samplers
│   └── training/                 # Leak-free stratified trainer & holdout evaluator
└── tests/                        # 45 automated unit & integration tests
```

---

## 📚 Documentation & Contributing

- [Contributing Guide](CONTRIBUTING.md)
- [Reproducibility Guide](docs/reproducibility_guide.md)
- [Hardware Acceleration Guide](docs/hardware_acceleration_guide.md)
- [macOS Apple Silicon Guide](docs/macos_apple_silicon_guide.md)

---

## 🛡️ License & Ethics

Distributed under the [MIT License](LICENSE). Designed for automated recycling facilities and environmental sustainability. Human beings and living organisms are strictly excluded from waste classification by design.
