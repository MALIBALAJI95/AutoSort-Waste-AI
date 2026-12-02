# Contributing to AutoSort AI (EdgeLoop Engine)

Thank you for contributing to **AutoSort AI**! We welcome bug reports, detection improvements, documentation updates, and new hardware deployment recipes.

---

## Development Setup

```bash
git clone https://github.com/MALIBALAJI95/EdgeLoop.git
cd EdgeLoop

python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Copy `.env.example` to `.env` if you want to customize ports, device preference (`cpu`, `mps`, `cuda`, or `auto`), or API tokens.

---

## Running Checks Before Submitting a PR

1. **Automated Unit & Integration Tests** (45 tests):
   ```bash
   pytest tests/ -v
   ```
2. **End-to-End Smoke Verification**:
   ```bash
   bash scripts/smoke_test.sh
   ```
3. **API Health & Inference Sanity Check**:
   ```bash
   uvicorn edgeloop.api.app:app --host 127.0.0.1 --port 8000 &
   curl -f http://127.0.0.1:8000/health
   ```

---

## Contribution Guidelines

- **Keep Inference Non-Living Focused**: Living organisms (people, faces, animals) must remain excluded from waste classification (`EXCLUDED_COCO_CLASSES` and human-body spatial checks in `src/edgeloop/inference/detector.py`).
- **Protect Model Governance**: Changes to training or promotion logic must preserve the statistical promotion gate (`ModelRegistry.promote_candidate`) so inferior models cannot overwrite the active champion without explicit force/override.
- **Avoid Personal Artifacts**: Do not commit SQLite databases (`*.db`), `.venv/`, candidate checkpoints (`artifacts/candidates/`), or personal camera snapshots (`data/incoming/`, `data/live_stream/`). Keep unit test fixtures synthetic or anonymized.
- **Document Config Changes**: If you add environment variables or thresholds in `configs/config.yaml`, document them in `.env.example` and `README.md`.

---

## Opening a Pull Request

1. Fork the repository and create a topic branch from `main`.
2. Ensure all 45 tests in `tests/` pass cleanly.
3. Describe the problem, your solution, and how you tested it in your pull request description.
