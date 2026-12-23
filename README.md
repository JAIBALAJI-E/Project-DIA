# Healthcare Assistant

A health chatbot that answers from PDFs you attach, from three built-in health PDFs, and otherwise
from the model's general knowledge. It shows the PDF text behind each answer.

It can use two kinds of model:

- **Online (Groq):** detailed answers, no Ollama needed. Use this when deployed.
- **Ollama:** free and private, on your own computer.

## Run on your computer

1. For online answers, create a key at https://console.groq.com/keys. Open
   `.streamlit/secrets.toml` in Notepad, put the key between the quotes and save.
   For offline answers, open Ollama instead (`llama3.1:8b` and `nomic-embed-text`).
2. Double-click `start.bat`.

If both are available, choose one under **Model** in the sidebar.

## Attach PDFs

Press **+** in the message box, choose one or more PDFs and ask about them. Limits: 10 files,
25 MB and 300 pages each. Files stay in memory for that chat only. Scanned PDFs are not supported.
Short files are read in full. For long files, the parts that match the question are used.

## Deploy on Streamlit Community Cloud

1. Put this folder in a **private** GitHub repository. `.gitignore` leaves out your key and
   `.venv`. If you upload through the GitHub website, leave those two out yourself.
2. At https://share.streamlit.io create an app from the repository, with `ui.py` as the main file.
3. In the advanced settings choose Python 3.12 and add this under **Secrets**:
   `GROQ_API_KEY = "your key"`

The free Groq plan has request limits per minute and per day, shared by everyone who uses the
app. When one model reaches its limit the app tries the next one in `models.py`. Your limits:
https://console.groq.com/settings/limits

## Add to the built-in PDFs

Copy PDFs into `data`, open Ollama and run `.venv\Scripts\python ingest.py`.

## Files

| File | Purpose |
| --- | --- |
| `ui.py` | Web interface |
| `ask.py` | Terminal interface (Ollama) |
| `assistant.py` | Search rules and instructions for the model |
| `attachments.py` | Reads the attached PDFs |
| `models.py` | Groq and Ollama settings |
| `search.py` | Word search |
| `safety.py` | Emergency and crisis checks |
| `ingest.py` | Indexes the built-in PDFs |
| `data`, `db` | Built-in PDFs and their search index |

Educational information only, not a diagnosis.
