# Agentic RAG with web scraping (CrewAI + Streamlit)

A Streamlit “chat with your PDF” app built with **CrewAI**:

- **Document RAG**: Upload a PDF, it gets indexed locally (in-memory Qdrant) and queried via `DocumentSearchTool`
- **Optional web search**: Uses Firecrawl web search when *no PDF is loaded*
- **Local LLM support**: Uses **Ollama** via CrewAI `LLM` (example: `llama3.2:3b`)

## Requirements

- Python **3.11+**
- (Optional, for local models) [Ollama](https://ollama.com/) running at `http://localhost:11434`
- API keys (depending on which app you run):
  - **Firecrawl**: used by `app_llama3.2.py` / `app_deep_seek.py`
  - **Serper**: used by `app.py`

## Setup

1) Create a virtualenv (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

2) Install dependencies

```bash
pip install -e .
```

3) Configure environment variables

Copy `.env.example` to `.env` and fill in keys:

```bash
cp .env.example .env
```

## Run

### Local Llama 3.2 + Firecrawl

```bash
streamlit run app_llama3.2.py
```

### Local Gemma + Firecrawl

```bash
streamlit run app_deep_seek.py
```

### Serper-based web search variant

```bash
streamlit run app.py
```

## How to use

1) Open the app in your browser (Streamlit prints the URL in your terminal).
2) Upload a PDF from the sidebar and wait for **“PDF indexed! Ready to chat.”**
3) Ask questions about the uploaded document.

## Troubleshooting

- **Generic web answers instead of PDF content**
  - Make sure you uploaded a PDF and saw **“PDF indexed! Ready to chat.”**
  - In `app_llama3.2.py` and `app_deep_seek.py`, the retriever is configured to use:
    - `DocumentSearchTool` **only when a PDF is loaded**
    - `FireCrawlWebSearchTool` **only when no PDF is loaded**

- **`ModuleNotFoundError: markitdown` (or similar)**
  - Install project deps: `pip install -e .`

- **Ollama errors**
  - Ensure Ollama is running at `http://localhost:11434`
  - Ensure the model is available:

```bash
ollama pull llama3.2:3b
```

## Project layout

- `app_llama3.2.py`: Streamlit app using Ollama `llama3.2:3b` + Firecrawl (only when no PDF loaded)
- `app_deep_seek.py`: Streamlit app using Ollama `gemma3:4b` + Firecrawl (only when no PDF loaded)
- `app.py`: Streamlit app using Serper web search
- `src/agentic_rag/tools/custom_tool.py`: `DocumentSearchTool` + `FireCrawlWebSearchTool`
- `knowledge/`: sample PDFs (e.g. `dspy.pdf`)
