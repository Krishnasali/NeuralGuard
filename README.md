# NeuralGuard

[![Verify](https://github.com/Krishnasali/NeuralGuard/actions/workflows/verify.yml/badge.svg)](https://github.com/Krishnasali/NeuralGuard/actions/workflows/verify.yml) · Python 3.12 · FastAPI · React · TypeScript

Review recompression residuals and sample video frames for closer inspection.

![NeuralGuard desktop dashboard](docs/desktop.png)

[Mobile screenshot](docs/mobile.png) · [Sample metrics](preview.svg)

## Try the workflow

Use a PNG, JPEG or a short MP4, MOV or WebM file. FFmpeg samples one frame per second for up to 30 seconds. The image preview pairs the source with absolute RGB differences after JPEG encoding at quality 90, amplified twelve times. The table reports mean and 95th percentile differences on the original 0–255 scale. The included synthetic shapes demonstrate compression effects.

### Train the optional classifier

Install **python -m pip install -r training.txt** and provide authorized, labeled images in data/train/real, data/train/fake, data/val/real and data/val/fake. Keep people and source videos disjoint across splits. Run **python model.py** in the project directory. Training downloads the ImageNet backbone on first use and fits a two-class head on frozen EfficientNet-B0 features. Restart the app with your locally trained weights.pt and choose classifier mode.

No trained deepfake weights are included. The mean fake-class softmax output is uncalibrated and depends entirely on training data. The residual heatmap describes image compression independently of that model. Do not infer authenticity or accuse anyone from these results.

## How it works

```mermaid
flowchart LR
  A["Decode media"] --> B["Measure residuals"] --> C["Inspect frames and model scores"]
```

[Analysis engine](engine.py) · [HTTP API](app.py) · [Dashboard](web/src/main.tsx) · [Domain tests](test_engine.py)

## Start with Docker

Run from the project root. Open [the dashboard](http://127.0.0.1:8000) and use the sample input first.

```sh
docker build -t neuralguard .
docker run --rm -p 127.0.0.1:8000:8000 neuralguard
```

The single container uses SQLite for recent activity. For persistent PostgreSQL history, set a local, URL-safe `DB_PASSWORD` in your environment or an untracked `.env` file and run `docker compose up --build`. Remember to stop the standalone container first. The activity table stores mode and timestamp only.

## Native development

On a native installation, first install **ffmpeg** or its equivalent for your OS. Docker includes these utilities. Use Python 3.12 and Node.js 22. Create and activate a virtual environment before installing dependencies.

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux and macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
npm --prefix web install
npm --prefix web run build
python -m uvicorn app:app --reload
```

Open [interactive API docs](http://127.0.0.1:8000/docs). Try `GET /api/demo`, then submit a multipart request to `POST /api/analyze`. The fields are `mode`, `query` and optional `files`. The allowed modes are **Artifact inspection**, **EfficientNet classifier**. The upload limit is 16 MiB total. Reset restores the sample. Download JSON for analysis or print the report to PDF.

## Verification

Run `python -m unittest -v` from the repository root. GitHub Actions checks the Python suite, compiles the frontend, submits the sample in Chrome at desktop and mobile sizes and tests the JSON export. Download **dashboard-previews** from a successful [workflow run](https://github.com/Krishnasali/NeuralGuard/actions) for browser screenshots. The screenshots show the synthetic example in Chrome.

This is a single-user portfolio project. Run it locally with trusted inputs. It has no user authentication or multi-tenant isolation. The demo is for learning and evaluation.

Maintained by [Krishna Sali](https://github.com/Krishnasali) · Developed with AI assistance.
