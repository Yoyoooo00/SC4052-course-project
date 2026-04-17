# PaperDigest

PaperDigest is a small Flask web app for a course project on Research Paper Summarization-as-a-Service.

Backend flow:

1. User uploads a PDF paper.
2. Flask receives the file.
3. The backend extracts text with `pypdf`.
4. The backend sends the paper text to a local Ollama model.
5. The model returns structured JSON for the summary.
6. The frontend renders the result in the browser.

If Ollama is not running or the selected model is not available, the app falls back to a simple local non-LLM summarizer so the demo still works.

## Files and their purpose

### `requirements.txt`

Lists the Python packages needed by the project.

- `Flask`: web server and template rendering
- `pypdf`: PDF text extraction

### `app.py`

The Flask backend entry point.

- defines routes
- accepts the uploaded PDF
- reads the selected local model name from the form
- calls `summarize_pdf(...)`
- renders the result page

### `summarizer.py`

The backend AI layer.

- extracts text from the PDF
- calls the local Ollama HTTP API
- asks the model to return JSON
- normalizes the model output
- falls back to a local summarizer if Ollama is unavailable

### `templates/index.html`

Frontend template.

- upload form
- model selector
- summary display

### `static/styles.css`

Frontend styling.

## Ollama setup

1. Install Ollama for Windows from the official site:
   [Ollama](https://ollama.com/download)
2. Start Ollama.
3. Pull at least one model:

```powershell
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama pull phi3:mini
```

## Setup

### 1. Create and activate your environment

```powershell
conda create -n paperdigest python=3.11 -y
conda activate paperdigest
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Run the app

```powershell
python app.py
```

### 4. Open the app

```text
http://127.0.0.1:5000
```
