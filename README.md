# 🏥 Healthcare Assistant (Project DIA)

A health chatbot that answers questions from PDFs and shows the text behind each answer. Attach
your own PDFs, such as a lab report, or ask about the built-in health references.

Built with Python, Streamlit, LangChain, Chroma, Groq and Ollama by **Impact Igniters**.

**▶ Try it live: https://healthcare-chatbott.streamlit.app**

![Healthcare Assistant start screen](docs/screenshot.png)

> **Educational information only.** This is not a diagnosis or a treatment plan. In an emergency in
> India, call **112** or **108**.

## Features

- **Attach PDFs:** ask questions about up to 10 files in one chat, with follow-up questions.
- **Visible sources:** open the exact PDF text and page used for each answer.
- **Built-in references:** three health PDFs are searched when they cover the question.
- **Online or offline:** use Groq for detailed answers, or Ollama to keep everything on your computer.
- **Safety checks:** possible emergencies and messages about self-harm are caught by fixed rules
  before the model replies.
- **Private chats:** attached files stay in memory for that chat only and are never saved to disk.

## How it works

```mermaid
flowchart TD
    Q[Question] --> S{Safety check}
    S -->|Self-harm| H[Helpline message]
    S -->|Otherwise| F[Find matching text in<br>attached and built-in PDFs]
    F --> M[Groq or Ollama writes the answer]
    M --> A[Answer with PDF sources]
```

With Groq, the model names the topic and the PDFs are searched by keyword (BM25). With Ollama, the
built-in PDFs are searched by meaning, using `nomic-embed-text` embeddings stored in Chroma.

## Run on your computer

You need Python 3.10 to 3.13.

```
git clone https://github.com/JAIBALAJI-E/Project-DIA.git
cd Project-DIA
```

Then set up one of these, or both:

- **Groq (online):** create a key at https://console.groq.com/keys. Make a file named
  `.streamlit/secrets.toml` containing:

  ```toml
  GROQ_API_KEY = "your key"
  ```

  Never upload this file. `.gitignore` already leaves it out.
- **Ollama (offline):** install it from https://ollama.com and run:

  ```
  ollama pull llama3.1:8b
  ollama pull nomic-embed-text
  ```

**Windows:** double-click `start.bat`. The first start installs the packages.

**macOS or Linux:**

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run ui.py
```

If both are set up, choose one under **Model** in the sidebar.

## Deploy on Streamlit Community Cloud

1. At https://share.streamlit.io create an app from this repository, with branch `main` and main
   file `ui.py`.
2. In the advanced settings choose Python 3.12 and add `GROQ_API_KEY = "your key"` under **Secrets**.

GitHub Pages cannot run this app, because it needs a Python server.

## Limits

- PDFs can be up to 25 MB and 300 pages each. Scanned PDFs are not supported.
- Short files are read in full. For long files, only the parts that match the question are used.
- With Groq, questions and parts of the PDFs are sent to Groq. Remove names and ID numbers from
  medical reports first.
- The free Groq plan has [request limits](https://console.groq.com/settings/limits), shared by
  everyone who uses the app. If one model is full, the app tries the next one in `models.py`.
- AI answers can be wrong. Check important information with a health professional.

## Add built-in PDFs

Copy PDFs into `data`, open Ollama and run `python ingest.py` inside the virtual environment.

## Project files

| File | Purpose |
| --- | --- |
| `ui.py` | Web interface |
| `ask.py` | Terminal interface (Ollama) |
| `assistant.py` | Search rules and instructions for the model |
| `attachments.py` | Reads attached PDFs |
| `models.py` | Groq and Ollama settings |
| `search.py` | Keyword search |
| `safety.py` | Emergency and self-harm checks |
| `ingest.py` | Indexes the built-in PDFs |
| `data`, `db` | Built-in PDFs and their search index |
