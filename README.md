<div id="top" align="center">

<img src="./assets/hero-banner.svg" alt="Placement Prep 2026 Overview Banner" width="100%" />

<br/><br/>

[![Python 3.12](https://img.shields.io/badge/Python-3.12-0D1117?style=flat-square&logo=python&logoColor=58A6FF)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Apps-0D1117?style=flat-square&logo=streamlit&logoColor=FF4B4B)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-0D1117?style=flat-square&logo=chainlink&logoColor=3FB950)](https://www.langchain.com/)
[![Ollama](https://img.shields.io/badge/Ollama-llama3.2-0D1117?style=flat-square&logo=ollama&logoColor=F0F6FC)](https://ollama.com/)
[![Repo Size](https://img.shields.io/github/repo-size/SARTHAKSONAWANE01/Dec-Training?style=flat-square&color=1F6FEB)](https://github.com/SARTHAKSONAWANE01/Dec-Training)
[![Last Commit](https://img.shields.io/github/last-commit/SARTHAKSONAWANE01/Dec-Training?style=flat-square&color=238636)](https://github.com/SARTHAKSONAWANE01/Dec-Training/commits)

[Modules](#modules) • [Architecture](#architecture) • [Quick Start](#quick-start) • [Project Structure](#project-structure) • [Tech Stack](#tech-stack) • [Troubleshooting](#troubleshooting)

</div>

---

## Overview

**Placement Prep 2026** is a local AI engineering and Python learning repository covering:

- **Streamlit Applications** — a streaming local LLM chatbot via Ollama and an interactive widget lab.
- **RAG Pipelines** — end-to-end text and PDF ingestion, chunking, HuggingFace embeddings, and FAISS vector search.
- **Data Analysis** — tabular analytics and visualization mini-projects using NumPy, Pandas, and Matplotlib.

Everything runs locally on macOS (`myenv/` + Ollama on `127.0.0.1:11434`) without external LLM API keys.

---

## Modules

| Area | Entry Point | Description |
|---|---|---|
| **Streamlit Chat (SGPT)** | [`apps/app.py`](./apps/app.py) | Streaming conversational UI with `ChatOllama`, installed model selector (`llama3.2`), temperature & context-window tuning, personas, and saved chat history (port `8502`). |
| **C++ RAG QA Bot** | [`apps/cppApp.py`](./apps/cppApp.py) | Streamlit RAG Q&A bot over [`CppData.txt`](./rag/text-rag/CppData.txt) using `FAISS`, `all-MiniLM-L6-v2`, and `OllamaLLM` (`llama3.2`) (port `8503`). |
| **Streamlit Controls** | [`apps/streamlitcontrols.py`](./apps/streamlitcontrols.py) | UI playground covering buttons, CSV upload (`pandas`), radio view toggles, and `st.form` (port `8501`). |
| **Text RAG** | [`rag/text-rag/cppData.ipynb`](./rag/text-rag/cppData.ipynb) | Loads [`CppData.txt`](./rag/text-rag/CppData.txt) with `TextLoader`, splits chunks, embeds via `all-MiniLM-L6-v2`, and queries `FAISS`. |
| **PDF RAG** | [`rag/pdf-rag/pdfdata.ipynb`](./rag/pdf-rag/pdfdata.ipynb) | PDF RAG notebook paired with [`AYN.pdf`](./rag/pdf-rag/AYN.pdf) (*Attention Is All You Need*) using `PyPDFLoader` and `pypdf`. |
| **Data Analysis** | [`data-analysis/miniproject1.ipynb`](./data-analysis/miniproject1.ipynb) | Student marks and grade classification analysis with `NumPy`, `Pandas`, and `Matplotlib` bar charts. |

<details>
<summary><b>Module Details &amp; Key APIs</b></summary>

### 1. Streaming Ollama Chatbot (SGPT) — [`apps/app.py`](./apps/app.py)
- **Model & Parameters:** Sidebar `st.selectbox("Model", ...)` (auto-detects local Ollama models, defaulting to `llama3.2`), `st.slider("Temperature", 0.0, 1.0, ...)`, and `st.select_slider("Context Window (tokens)", [2048, 4096, 8192])`.
- **Personas & Persistence:** Built-in & custom system prompts plus recent chat history saved locally in `~/.sgpt/chats.json` with Markdown export.
- **Streaming:** `st.write_stream(llm.stream(...))` via `ChatOllama`.

### 2. C++ RAG QA Bot — [`apps/cppApp.py`](./apps/cppApp.py)
- **Cached Vector Store (`build_db`):** Loads [`rag/text-rag/CppData.txt`](./rag/text-rag/CppData.txt) with `TextLoader`, splits with `RecursiveCharacterTextSplitter`, embeds via `all-MiniLM-L6-v2`, and indexes in `FAISS`.
- **Grounded Generation (`get_llm`):** Queries `OllamaLLM(model="llama3.2")` with retrieved chunks and displays the matching context in an expander.

### 3. Streamlit Controls Lab — [`apps/streamlitcontrols.py`](./apps/streamlitcontrols.py)
- **Widgets:** `st.text_input`, `st.button`, `st.radio`, and batched `st.form`.
- **CSV Upload:** `st.file_uploader("upload a csv", type="csv")` parsed with `pd.read_csv`.

### 4. Text &amp; PDF RAG — [`rag/text-rag/`](./rag/text-rag) &amp; [`rag/pdf-rag/`](./rag/pdf-rag)
- **Loaders:** `TextLoader` for plain text (`CppData.txt`) and `PyPDFLoader` (`pypdf`) for multi-page PDFs (`AYN.pdf`).
- **Chunking:** `RecursiveCharacterTextSplitter` from `langchain_text_splitters`.
- **Embeddings & Search:** `HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")` indexed into `FAISS.from_documents(...)` and queried with `db.similarity_search(query)`.

### 5. Student Grades Analysis — [`data-analysis/miniproject1.ipynb`](./data-analysis/miniproject1.ipynb)
- Builds a student scores `DataFrame` (`Math`, `Science`, `English`), computes per-student averages and totals with `NumPy`, assigns letter grades (`A`/`B`/`C`/`F`), and plots student and subject averages with `Matplotlib`.

</details>

---

## Architecture

<img src="./assets/architecture-flow.svg" alt="Streaming Chat and RAG Architecture" width="100%" />

---

## Quick Start

### 1. Activate environment &amp; install dependencies

```bash
source myenv/bin/activate
pip install -r requirements.txt
```

### 2. Start Ollama &amp; pull the local model

```bash
brew install ollama   # if not already installed
ollama serve
ollama pull llama3.2
```

### 3. Run the Streamlit apps

```bash
./myenv/bin/python -m streamlit run apps/streamlitcontrols.py --server.port 8501
./myenv/bin/python -m streamlit run apps/app.py --server.port 8502
./myenv/bin/python -m streamlit run apps/cppApp.py --server.port 8503
```

### 4. Run the notebooks

Open any `.ipynb` file in VS Code (`rag/text-rag/cppData.ipynb`, `rag/pdf-rag/pdfdata.ipynb`, or `data-analysis/miniproject1.ipynb`) and select the `myenv` Python kernel.

---

## Project Structure

```text
Placement Prep 2026/
├── .gitignore
├── README.md
├── requirements.txt
├── myenv/                            # Local Python 3.12 virtual environment
├── assets/
│   ├── hero-banner.svg               # Static header visual
│   └── architecture-flow.svg         # Chat & RAG pipeline diagram
├── apps/
│   ├── app.py                        # Streaming Ollama + LangChain chatbot (SGPT)
│   ├── cppApp.py                     # C++ RAG Q&A Streamlit app
│   └── streamlitcontrols.py          # Interactive Streamlit controls lab
├── rag/
│   ├── miniprojects/
│   │   └── miniproject1.ipynb        # Student marks & grades practice notebook
│   ├── text-rag/
│   │   ├── cppData.ipynb             # TextLoader + FAISS RAG notebook
│   │   └── CppData.txt               # C++ text corpus
│   └── pdf-rag/
│       ├── pdfdata.ipynb             # PyPDFLoader + FAISS RAG notebook
│       └── AYN.pdf                   # Attention Is All You Need PDF
└── data-analysis/
    └── miniproject1.ipynb            # NumPy, Pandas & Matplotlib analysis
```

---

## Tech Stack

| Layer | Libraries &amp; Tools |
|---|---|
| **UI & Apps** | `streamlit`, `pandas` |
| **Data & Plotting** | `numpy`, `pandas`, `matplotlib` |
| **LLM & RAG** | `langchain`, `langchain-community`, `langchain-ollama`, `langchain-text-splitters`, `pypdf` |
| **Embeddings & Vector DB** | `langchain-huggingface`, `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu` |
| **Local Inference** | `ollama` (`llama3.2`) |

---

## Troubleshooting

<details>
<summary><b><code>Error connecting to Ollama: [Errno 61] Connection refused</code></b></summary>

Ollama is not running on port `11434`. Start it in a terminal before sending messages:

```bash
ollama serve
```

</details>

<details>
<summary><b><code>404 model not found</code> in the chatbot</b></summary>

Confirm the model entered in the sidebar is pulled locally:

```bash
ollama list
ollama pull llama3.2
```

</details>

<details>
<summary><b><code>No such file or directory: .../Dec Training/myenv/bin/python3.12</code></b></summary>

If `myenv` was created before the folder was renamed to `Placement Prep 2026`, launch commands through Python directly:

```bash
./myenv/bin/python -m streamlit run apps/cppApp.py --server.port 8503
```

Or recreate `myenv` cleanly in the renamed folder:

```bash
rm -rf myenv && python3 -m venv myenv && ./myenv/bin/pip install -r requirements.txt
```

</details>

<details>
<summary><b><code>ModuleNotFoundError</code> inside a notebook</b></summary>

Ensure VS Code's notebook kernel is set to `./myenv/bin/python`, then run:

```bash
./myenv/bin/pip install -r requirements.txt
```

</details>

---

<div align="center">

[Back to top](#top)

</div>
