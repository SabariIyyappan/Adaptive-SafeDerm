# Adaptive SafeDerm

Risk-aware adaptive MC-Dropout for dermoscopic skin-lesion classification (CMPE 295, SJSU).
Research results: `results/wb2/summary.md`.

> **Research prototype, not a diagnosis.** "TRUSTED RESULT" means the model's own checks passed. It never means benign or safe.

## Run the app

```bash
pip install -r env/requirements.txt
streamlit run app/streamlit_app.py
```

The app has three pages:

| Page | Needs the checkpoint? | What it shows |
|---|---|---|
| **Upload & Analyze** (`app/streamlit_app.py`) | yes, for live results | Upload an image or pick an example; shows the TRUSTED / NEEDS REVIEW decision, reasons, tier, calibrated probabilities, Grad-CAM, passes used and latency |
| **Evaluation** (`app/pages/2_Evaluation.py`) | no | Metric cards, method comparison, compute vs safety, coverage vs risk, stop passes, tiers, reliability, confusion matrix, ROC, melanoma audit |
| **Overview** (`app/pages/3_Overview.py`) | no | Pipeline diagram, paper vs ours, figure gallery, next steps |

**Checkpoint.** The V1 `best.pt` (SHA256 `901a73a6…f9ae0d`) is shared privately and is never committed. Point the app at it either way:

```bash
export SAFEDERM_CKPT=/path/to/best.pt        # Windows PowerShell: $env:SAFEDERM_CKPT="C:\path\best.pt"
```

or paste the path into the sidebar field. Without a checkpoint, page 1 can still run the six bundled examples in **REPLAY** mode: their saved 50 MC logits go through the same controller, with no heatmap. Other uploads are refused with a message rather than shown with someone else's result. Pages 2–3 work normally.

`pytest tests/app` checks the pipeline. Live tests run when `SAFEDERM_CKPT` is set; image tests need the test images (`python -m src.wb2.sampling.fetch_images --splits test`). Parity and latency results are in the note at the top of `tests/app/test_pipeline.py`.

Every number on pages 2–3 is read from files in `results/wb2/`, `configs/wb2_controller.yaml` and `app/data/` (provenance in `app/data/SOURCES.md`); each chart names its source file.
