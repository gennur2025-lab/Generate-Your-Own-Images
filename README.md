# Dreamlike Diffusion 1.0 Streamlit App

A production-ready Streamlit web application for generating AI images from text prompts using the Hugging Face Stable Diffusion model [`dreamlike-art/dreamlike-diffusion-1.0`](https://huggingface.co/dreamlike-art/dreamlike-diffusion-1.0).

## Features

- Clean Streamlit UI with a pre-filled example prompt, loading spinner, empty-prompt validation, and one-click PNG download.
- Cached model loading via `@st.cache_resource` so the pipeline is initialized only once per container instance.
- Automatic hardware detection: uses `cuda` (`torch.float16`) when an NVIDIA GPU is available and falls back gracefully to `cpu` (`torch.float32`) in CPU-only environments such as standard Google Cloud Run.
- Ready-to-deploy `Dockerfile` configured for port `8080` with CORS and XSRF protection disabled for cloud hosting compatibility.

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── Dockerfile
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

> **Note:** On machines with an NVIDIA GPU, install a CUDA-enabled build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) if `pip install torch` selects a CPU-only wheel on your platform.

### 3. Start the Streamlit app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. The first generation downloads the model weights from Hugging Face and caches them locally.

---

## Docker Build & Local Container Test

Build the image:

```bash
docker build -t dreamlike-diffusion-app .
```

Run the container locally on port `8080`:

```bash
docker run --rm -p 8080:8080 dreamlike-diffusion-app
```

Visit `http://localhost:8080`.

---

## Deploying to Google Cloud Run

### Prerequisites

- A Google Cloud project with billing enabled.
- [Google Cloud CLI (`gcloud`)](https://cloud.google.com/sdk/docs/install) installed and authenticated.
- Docker installed locally (or use Cloud Build).

Set environment variables for convenience:

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"
export REPO_NAME="ai-apps"
export IMAGE_NAME="dreamlike-diffusion-app"
export SERVICE_NAME="dreamlike-diffusion-app"

gcloud config set project "$PROJECT_ID"
```

### 1. Enable required Google Cloud APIs

```bash
gcloud services enable artifactregistry.googleapis.com run.googleapis.com
```

### 2. Create an Artifact Registry repository

```bash
gcloud artifacts repositories create "$REPO_NAME" \
  --repository-format=docker \
  --location="$REGION" \
  --description="Docker repository for AI web apps"
```

### 3. Configure Docker authentication for Artifact Registry

```bash
gcloud auth configure-docker "${REGION}-docker.pkg.dev"
```

### 4. Build and push the Docker image

```bash
export IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${IMAGE_NAME}:latest"

docker build -t "$IMAGE_URI" .
docker push "$IMAGE_URI"
```

*(Tip: On Apple Silicon or ARM machines, build for `linux/amd64` so the image runs on Cloud Run: `docker build --platform linux/amd64 -t "$IMAGE_URI" .`)*

### 5. Deploy to Google Cloud Run

#### Option A: Standard CPU Deployment

Stable Diffusion models require substantial memory to load weights and run inference. Allocate at least **8 GiB RAM** (16 GiB recommended for extra headroom) and **4 vCPUs**, and increase the request timeout because CPU inference takes longer per image:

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

#### Option B: GPU-Accelerated Deployment (Recommended for Production)

For fast image generation (a few seconds instead of minutes), deploy to Cloud Run with an NVIDIA L4 GPU in a [supported GPU region](https://cloud.google.com/run/docs/configuring/services/gpu). Cloud Run GPU services require at least **4 vCPUs** and **16 GiB RAM**:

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

> **Tip:** The `python:3.10-slim` + `pip install torch` image works out of the box for both CPU and standard PyPI CUDA wheels (on Linux `x86_64`, PyPI `torch` includes CUDA runtime libraries). In `app.py`, CUDA is detected automatically via `torch.cuda.is_available()`.

### Resource Recommendations Summary

| Deployment Mode | CPU | Memory | Timeout | Notes |
| --- | --- | --- | --- | --- |
| CPU-only (Testing / Low Traffic) | `4`–`8` vCPU | `8Gi`–`16Gi` | `900s` | Expect ~1–5 minutes per image depending on vCPUs |
| NVIDIA L4 GPU (Recommended) | `4`+ vCPU | `16Gi`+ | `300s` | Expect a few seconds per image after model load |
