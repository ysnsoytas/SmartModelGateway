# SmartModel Gateway

SmartModel Gateway is a powerful benchmarking and gateway platform for evaluating Large Language Models (LLMs) and Vision Models on Optical Character Recognition (OCR) and document extraction tasks. 

The platform supports benchmarking models across multiple document categories, calculating comprehensive rankings based on accuracy, latency, token consumption, and balanced efficiency.

---

## Key Features

- **Multi-Category OCR Benchmarking:** Pre-configured evaluation routines for different document types like `invoice`, `hand-written`, and `form`.
- **Advanced Efficiency Rankings:** Sorts models not just by accuracy, but also by custom efficiency scores derived from latency and input/output token counts.
- **Interactive Web Interface:** A sleek React dashboard to view rankings, compare model metrics, and upload custom documents for real-time OCR testing.
- **Multi-Provider Support:** Integrates with OpenRouter, Google Gemini, Groq, Mistral, Roboflow (GLM-OCR), Replicate, and HuggingFace.

---

## Project Structure

```text
├── agents/             # Benchmark evaluation and optimizer routines
├── core/               # API clients and local database helpers
├── data/               # Input datasets (golden datasets and validation sets)
│   ├── golden_datasets/
│   └── validation_set/
├── frontend/           # React + TypeScript Vite application
└── web_server.py       # FastAPI backend server
```

---

## Setup & Installation

### Prerequisites

- **Python 3.10+**
- **Node.js 18+**

### 1. Configuration (Environment Variables)

The application uses environment variables for routing requests and authenticating with AI providers.

1. Copy the template configuration file:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and fill in the API keys for the providers you want to test (e.g., `OPENROUTER_API_KEY`, `GOOGLE_API_KEY`, etc.).

---

### 2. Backend Installation

1. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the FastAPI server:
   ```bash
   python web_server.py
   ```
   The backend API will run at `http://127.0.0.1:8000`.

---

### 3. Frontend Installation

1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Install Node packages:
   ```bash
   npm install
   ```
3. Run the Vite development server:
   ```bash
   npm run dev
   ```
   The frontend UI will run at `http://localhost:5173`.

---

## Production Deployment

To serve the frontend directly from the FastAPI server (single-port deployment):

1. Build the frontend production assets:
   ```bash
   cd frontend
   ```
   ```bash
   npm run build
   ```
   This compiles the React application into `frontend/dist`.
2. Start the backend:
   ```bash
   cd ..
   python web_server.py
   ```
3. Navigate to `http://127.0.0.1:8000` in your browser. The backend automatically mounts and serves the static production build.

---

## License

This project is open-source. Feel free to clone, modify, and run your own benchmarks!
