# Dreamlike Diffusion Studio

A complete, production-ready Streamlit AI image generation studio powered by Hugging Face [`dreamlike-art/dreamlike-diffusion-1.0`](https://huggingface.co/dreamlike-art/dreamlike-diffusion-1.0).

## Features

- **Modern Studio Interface:** Two-column layout with quick example prompt chips, style enhancers, negative prompt controls, and a dark theme via `.streamlit/config.toml`.
- **Full Generation Controls:** Choose image dimensions (`512x512`, `768x512`, `512x768`, `640x640`), inference steps, CFG guidance scale, noise scheduler (`DPM++ 2M Karras`, `Euler Ancestral`, `DDIM`, `PNDM`), and reproducible seeds.
- **Live Progress & Session Gallery:** Step-by-step denoising progress bar, generation timing/metadata badges, PNG and JSON metadata downloads, one-click **Reuse Prompt & Seed**, and a session history gallery.
- **Hardware-Aware Execution:** Uses `@st.cache_resource` so the model loads only once, automatically selecting `cuda` (`torch.float16`) when an NVIDIA GPU is present and falling back gracefully to `cpu` (`torch.float32`).
- **Cloud & GitHub Ready:** Includes `Dockerfile` (with health check on port `8080`), `.streamlit/config.toml`, `.gitignore`, `.dockerignore`, and a GitHub Actions workflow.

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── deploy-cloud-run.yml
├── .streamlit/
│   └── config.toml
├── app.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

---

## Running Locally

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On NVIDIA GPU machines, install a CUDA-enabled PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) if `pip install torch` installs the CPU wheel.

### 3. Launch the app

```bash
streamlit run app.py
```

Visit `http://localhost:8501` in your browser. The first generation downloads the model weights from Hugging Face and caches them for future runs.

---

## Docker Build & Local Container Test

```bash
docker build -t dreamlike-diffusion-app .
docker run --rm -p 8080:8080 dreamlike-diffusion-app
```

Visit `http://localhost:8080`.

---

## Hosting & Deploying with GitHub

### 1. Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: Dreamlike Diffusion Studio"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### 2. Automated Cloud Run Deployment (GitHub Actions)

The included workflow at `.github/workflows/deploy-cloud-run.yml` validates Python syntax on every push and can automatically build and deploy to Google Cloud Run.

To enable automatic deployment:
1. Create an Artifact Registry Docker repo (`ai-apps` in `us-central1`, or adjust the workflow `env` values).
2. In your GitHub repository **Settings → Secrets and variables → Actions**:
   - Add **Secrets**: `GCP_PROJECT_ID` and `GCP_SA_KEY` (service account JSON with Artifact Registry Writer, Cloud Run Admin, and Service Account User roles).
   - Add **Variable**: `ENABLE_CLOUD_RUN_DEPLOY` = `true`.

---

## Manual Deployment to Google Cloud Run

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"
export REPO_NAME="ai-apps"
export IMAGE_NAME="dreamlike-diffusion-app"
export SERVICE_NAME="dreamlike-diffusion-app"

gcloud config set project "$PROJECT_ID"
gcloud services enable artifactregistry.googleapis.com run.googleapis.com

gcloud artifacts repositories create "$REPO_NAME" \
  --repository-format=docker \
  --location="$REGION" \
  --description="Docker repository for AI web apps"

gcloud auth configure-docker "${REGION}-docker.pkg.dev"

export IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${IMAGE_NAME}:latest"
docker build -t "$IMAGE_URI" .
docker push "$IMAGE_URI"
```

### CPU Deployment (Standard Cloud Run)

```bash
gcloud run deploy "$SERVICE_NAME" \
  --image="$IMAGE_URI" \
  --region="$REGION" \
  --platform=managed \
  --port=8080 \
  --memory=8Gi \
  --cpu=4 \
  --timeout=900 \
  --allow-unauthenticated
```

### GPU Deployment (Recommended for Fast Inference)

```bash
gcloud run deploy "$SERVICE_NAME" \
  --image="$IMAGE_URI" \
  --region="$REGION" \
  --platform=managed \
  --port=8080 \
  --memory=16Gi \
  --cpu=4 \
  --gpu=1 \
  --gpu-type=nvidia-l4 \
  --no-cpu-throttling \
  --timeout=300 \
  --allow-unauthenticated
```

| Deployment Mode | CPU | Memory | Timeout | Notes |
| --- | --- | --- | --- | --- |
| CPU-only | `4`–`8` vCPU | `8Gi`–`16Gi` | `900s` | Expect ~1–4 minutes per image |
| NVIDIA L4 GPU | `4`+ vCPU | `16Gi`+ | `300s` | Expect a few seconds per image after model load |
