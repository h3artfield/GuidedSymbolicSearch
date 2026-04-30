# GuidedSymbolicSearch

Guided symbolic rewriting and planning experiments, including:

- EML rewrite GPS
- lookahead and beam/MCTS planning
- lens induction and distillation
- strict holdout + transfer audits
- Streamlit UI for interactive rewrite guidance

## Streamlit App

This repo includes a Streamlit Cloud entrypoint:

- `streamlit_app.py` (deployment main file)
- app implementation in `eml_rewrite_gps_app.py`

### Deploy on Streamlit Community Cloud

1. Push this project to your GitHub repo.
2. In Streamlit Cloud, create app with:
   - **Repository:** `h3artfield/GuidedSymbolicSearch`
   - **Branch:** `main` (not `master`)
   - **Main file path:** `streamlit_app.py`
3. Deploy.

If deploy fails because file/branch does not exist, confirm the latest commit containing `streamlit_app.py` is pushed to `main`.

## Local Run

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Project Structure

- `eml_rewrite_gps.py` - core GPS analysis
- `eml_rewrite_gps_lookahead.py` - lookahead ranking
- `eml_rewrite_gps_app.py` - Streamlit UI logic
- `run_*.py` - experiment runners and benchmarks
- `phase*_outputs/` - generated experiment artifacts

## Reproducibility Notes

Most scripts write outputs to `phase4_outputs/` with explicit CSV/JSON/MD artifacts.
Use script-specific flags to control seeds, split modes, and compute budgets.

