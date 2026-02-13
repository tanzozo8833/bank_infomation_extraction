# Text Information Extraction (Bank Receipts)

Extract key fields from Vietnamese bank transfer receipts/screenshots using OCR and lightweight NLP. The pipeline combines PaddleOCR/VietOCR for text detection/recognition and a smart classifier to select the most relevant lines.

## Features
- OCR detection and recognition for Vietnamese receipts.
- Spatial grouping (DBSCAN) to keep related lines together.
- Zero-shot text classification (SentenceTransformers) to label regions.
- Heuristics to extract: recipient bank, recipient account, amount, datetime.
- JSON outputs for downstream usage and debugging.

## Project Structure
- [smart_bank.py](smart_bank.py): End-to-end script that runs OCR and extracts fields into `result.json`.
- [main.ipynb](main.ipynb): Notebook pipeline using PaddleOCR + VietOCR to create `ket_qua.json` and demo text parsing.
- [ket_qua.json](ket_qua.json): OCR text lines per image (produced by the notebook).
- [ket_qua_final.json](ket_qua_final.json): Example final aggregation of fields.
- [result.json](result.json): Output from `smart_bank.py` with fields and debug regions.
- [img/](img): Input images (bank receipts/screenshots).
- [test/](test): Optional test assets.

## Requirements
- Python 3.9+
- Windows or Linux (GPU optional)

Packages (core):
- `paddleocr`, `sentence-transformers`, `scikit-learn`, `numpy`, `opencv-python`, `torch` (CPU or GPU), `Pillow`
- Notebook pipeline additionally uses `vietocr`, `fuzzywuzzy`, `python-Levenshtein`

## Installation
Create a virtual environment and install dependencies (CPU example):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install paddleocr sentence-transformers scikit-learn numpy opencv-python pillow fuzzywuzzy python-Levenshtein torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
# For notebook pipeline:
pip install vietocr
```

Notes:
- For GPU acceleration, install the CUDA-compatible `torch` and (optionally) `paddlepaddle-gpu` following the frameworks' official docs.

## Quick Start
1) Put your receipt images into [img/](img).

2) Run the smart extractor (produces `result.json`):
```bash
python smart_bank.py
```
Output example schema:
```json
{
  "image": "1.png",
  "fields": {
    "recipient_bank": ["MB"],
    "recipient_account": ["19039807665019"],
    "amount": "800,000 VND",
    "datetime": "18:52 - 19/10/2025"
  },
  "debug_regions": [
    {"region_text": "...", "predicted_label": "amount", "confidence": 0.87}
  ]
}
```

3) (Optional) Run the notebook pipeline to produce `ket_qua.json` and demo NLP:
- Open and execute [main.ipynb](main.ipynb) cells sequentially.
- It will detect text regions, recognize text lines, and write `ket_qua.json`.

## How It Works
- PaddleOCR detects text boxes; VietOCR (notebook) or PaddleOCR (script) recognizes text.
- Lines are clustered spatially (DBSCAN) and classified with SentenceTransformer embeddings.
- Simple regex/heuristics extract final values for four target fields.

## Troubleshooting
- Missing GPU: The script auto-falls back to CPU; performance may be slower.
- Font/encoding artifacts: OCR may produce slightly noisy text; post-processing handles common cases.
- Install issues on Windows: Use the CPU `torch` wheel shown above, or follow PyTorch/Paddle official install guides for CUDA.

## Roadmap
- Improve bank name normalization and fuzzy matching.
- Add robust datetime parsing for multiple formats.
- Provide a consolidated `requirements.txt` and Dockerfile.

## Acknowledgments
- PaddleOCR, VietOCR, SentenceTransformers, scikit-learn, NumPy, OpenCV, PyTorch.
