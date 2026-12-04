<div id="top" align="center">

<img src="./assets/hero-banner.svg" alt="Placement Prep 2026 Monochrome Banner" width="100%" />

<br/><br/>

[![Python 3.12](https://img.shields.io/badge/Python-3.12-18181B?style=flat-square&labelColor=09090B&logo=python&logoColor=FAFAFA)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Apps-18181B?style=flat-square&labelColor=09090B&logo=streamlit&logoColor=FAFAFA)](https://streamlit.io/)
[![Ollama](https://img.shields.io/badge/Ollama-llama3.2-18181B?style=flat-square&labelColor=09090B&logo=ollama&logoColor=FAFAFA)](https://ollama.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-18181B?style=flat-square&labelColor=09090B&logo=scikitlearn&logoColor=FAFAFA)](https://scikit-learn.org/)

[Chatbot](#chatbot-interface) • [Architecture](#architecture) • [Modules](#modules) • [Quick Start](#quick-start) • [Structure](#project-structure)

</div>

---

## Chatbot Interface

<div align="center">

<img src="./assets/chatbot-demo.svg" alt="Interactive SGPT Monochrome Chatbot Demo" width="100%" />

</div>

---

## Architecture

<img src="./assets/architecture-flow.svg" alt="Detailed Monochrome Architecture Diagram" width="100%" />

### Detailed Component Breakdown

| Layer / Pipeline | Components &amp; Data Flow | Key Configuration &amp; Storage |
|---|---|---|
| **Local Runtime** | Isolated `myenv/` (`Python 3.12`) communicates with the local Ollama server over loopback HTTP without external API keys. | `OLLAMA_HOST=http://127.0.0.1:11434` (`trust_env=False` proxy bypass) |
| **Streaming Chat (`apps/app.py`)** | `st.chat_input()` → Persona + `HumanMessage`/`AIMessage` history → `ChatOllama.stream()` → `st.write_stream()` token render. | Port `8502` · Model `llama3.2` · `num_ctx` (`2048`/`4096`/`8192`) · Persisted in `~/.sgpt/chats.json` (max `20` chats) |
| **RAG QA App (`apps/cppApp.py`)** | `TextLoader` (`CppData.txt`) → `RecursiveCharacterTextSplitter` → `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) → `FAISS` → `similarity_search()` → `OllamaLLM(llama3.2)`. | Port `8503` · `@st.cache_resource` DB &amp; LLM · `chunk_size=1000`, `chunk_overlap=200` |
| **RAG Notebooks (`rag/`)** | Loads [`CppData.txt`](./Resources/CppData.txt) (`TextLoader`) or [`AYN.pdf`](./Resources/AYN.pdf) (`PyPDFLoader`), chunks text, builds `FAISS` vector index, and runs similarity retrieval. | `all-MiniLM-L6-v2` via `sentence-transformers` + `faiss-cpu` |
| **ML Pipelines (`ML/`)** | Raw CSV ingestion (`Resources/`) → `SimpleImputer(mean)` → `ColumnTransformer` (`OneHotEncoder` / `OrdinalEncoder`) → `train_test_split` (`80/20`) → `StandardScaler` (fit on train only) → `LinearRegression`. | `Data.csv`, `Churn_Modelling.csv` (`10k` rows), `Salary_Data.csv`, `score.csv`, `50_Startups.csv` |
| **Analytics (`data-analysis/`)** | Tabular `DataFrame` creation, `NumPy` row/column aggregations, grade classification, and `Matplotlib` bar plots. | `miniproject1.ipynb` (`Math`, `Science`, `English`) |

---

## Modules

| Area | Entry Point | Description |
|---|---|---|
| **Streamlit Chat (SGPT)** | [`apps/app.py`](./apps/app.py) | Streaming conversational UI with `ChatOllama`, installed model selector (`llama3.2`), temperature &amp; context-window tuning, personas, and saved chat history (port `8502`). |
| **C++ RAG QA Bot** | [`apps/cppApp.py`](./apps/cppApp.py) | Streamlit RAG Q&amp;A bot over [`CppData.txt`](./Resources/CppData.txt) using `FAISS`, `all-MiniLM-L6-v2`, and `OllamaLLM` (`llama3.2`) (port `8503`). |
| **Streamlit Controls** | [`apps/streamlitcontrols.py`](./apps/streamlitcontrols.py) | UI playground covering buttons, CSV upload (`pandas`), radio view toggles, and `st.form` (port `8501`). |
| **Text RAG** | [`rag/text-rag/cppData.ipynb`](./rag/text-rag/cppData.ipynb) | Loads [`CppData.txt`](./Resources/CppData.txt) with `TextLoader`, splits chunks, embeds via `all-MiniLM-L6-v2`, and queries `FAISS`. |
| **PDF RAG** | [`rag/pdf-rag/pdfdata.ipynb`](./rag/pdf-rag/pdfdata.ipynb) | PDF RAG notebook paired with [`AYN.pdf`](./Resources/AYN.pdf) (*Attention Is All You Need*) using `PyPDFLoader` and `pypdf`. |
| **Data Preprocessing** | [`ML/dataPreprocessing.ipynb`](./ML/dataPreprocessing.ipynb) | Missing-value mean imputation (`SimpleImputer`) on [`Data.csv`](./Resources/Data.csv). |
| **Churn Preprocessing** | [`ML/churnPreprocessing.ipynb`](./ML/churnPreprocessing.ipynb) | `OneHotEncoder` (`Geography`), `OrdinalEncoder` (`Gender`), stratified split, and `StandardScaler` on [`Churn_Modelling.csv`](./Resources/Churn_Modelling.csv). |
| **Simple Linear Regression** | [`ML/SLR/SLR.ipynb`](./ML/SLR/SLR.ipynb) • [`ML/SLR/scoreSLR.ipynb`](./ML/SLR/scoreSLR.ipynb) | Trains `LinearRegression` models on [`Salary_Data.csv`](./Resources/Salary_Data.csv) and [`score.csv`](./Resources/score.csv) with train/test plots. |
| **Multiple Linear Regression** | [`ML/MLR/StartupsMLR.ipynb`](./ML/MLR/StartupsMLR.ipynb) | Multi-feature profit prediction on [`50_Startups.csv`](./Resources/50_Startups.csv) with `OneHotEncoder` (`State`) and predicted vs. actual plots. |
| **Data Analysis** | [`data-analysis/miniproject1.ipynb`](./data-analysis/miniproject1.ipynb) | Student marks and grade classification analysis with `NumPy`, `Pandas`, and `Matplotlib` bar charts. |

<details>
<summary><b>Module Details &amp; Key APIs</b></summary>

### 1. Streaming Ollama Chatbot (SGPT) — [`apps/app.py`](./apps/app.py)
- **Model & Parameters:** Sidebar `st.selectbox("Model", ...)` (auto-detects local Ollama models, defaulting to `llama3.2`), `st.slider("Temperature", ...)`, and `st.select_slider("Context Window (tokens)", [2048, 4096, 8192])`.
- **Personas & Persistence:** Built-in & custom system prompts plus recent chat history saved locally in `~/.sgpt/chats.json` with Markdown export.
- **Streaming:** `st.write_stream(llm.stream(...))` via `ChatOllama`.

### 2. C++ RAG QA Bot — [`apps/cppApp.py`](./apps/cppApp.py)
- **Cached Vector Store (`build_db`):** Loads `CppData.txt` with `TextLoader`, splits with `RecursiveCharacterTextSplitter`, embeds via `all-MiniLM-L6-v2`, and indexes in `FAISS`.
- **Grounded Generation (`get_llm`):** Queries `OllamaLLM(model="llama3.2")` with retrieved chunks and displays matching context in an expander.

### 3. Streamlit Controls Lab — [`apps/streamlitcontrols.py`](./apps/streamlitcontrols.py)
- **Widgets:** `st.text_input`, `st.button`, `st.radio`, and batched `st.form`.
- **CSV Upload:** `st.file_uploader("upload a csv", type="csv")` parsed with `pd.read_csv`.

### 4. Text &amp; PDF RAG — [`rag/text-rag/`](./rag/text-rag) &amp; [`rag/pdf-rag/`](./rag/pdf-rag)
- **Loaders:** `TextLoader` for plain text ([`Resources/CppData.txt`](./Resources/CppData.txt)) and `PyPDFLoader` (`pypdf`) for multi-page PDFs ([`Resources/AYN.pdf`](./Resources/AYN.pdf)).
- **Chunking & Search:** `RecursiveCharacterTextSplitter` + `HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")` indexed into `FAISS.from_documents(...)`.

### 5. Machine Learning Notebooks — [`ML/`](./ML)
- **Preprocessing:** `SimpleImputer`, `ColumnTransformer`, `OneHotEncoder`, `OrdinalEncoder`, `train_test_split`, and `StandardScaler`.
- **Regression (`SLR` &amp; `MLR`):** `LinearRegression().fit(...)` with custom predictions and `Matplotlib` visualizations across `Salary_Data.csv`, `score.csv`, and `50_Startups.csv`.

### 6. Student Grades Analysis — [`data-analysis/miniproject1.ipynb`](./data-analysis/miniproject1.ipynb)
- Builds a student scores `DataFrame` (`Math`, `Science`, `English`), computes per-student averages and totals with `NumPy`, assigns letter grades (`A`/`B`/`C`/`F`), and plots student and subject averages with `Matplotlib`.

</details>

---

## Quick Start

### 1. Start Ollama &amp; pull the local model

```bash
brew install ollama   # if not already installed
ollama serve
ollama pull llama3.2
```

### 2. Run the Streamlit apps

```bash
./myenv/bin/python -m streamlit run apps/streamlitcontrols.py --server.port 8501
./myenv/bin/python -m streamlit run apps/app.py --server.port 8502
./myenv/bin/python -m streamlit run apps/cppApp.py --server.port 8503
```

### 3. Run the notebooks

Open any `.ipynb` file in VS Code (`ML/`, `rag/`, or `data-analysis/`) and select the `myenv` Python kernel.

---

## Project Structure

```text
Placement Prep 2026/
├── .gitignore
├── README.md
├── requirements.txt
├── myenv/                            # Local Python 3.12 virtual environment
├── assets/
│   ├── hero-banner.svg               # Minimal animated monochrome header
│   ├── chatbot-demo.svg              # Animated monochrome SGPT UI preview
│   └── architecture-flow.svg         # Detailed animated monochrome architecture
├── apps/
│   ├── app.py                        # Streaming Ollama + LangChain chatbot (SGPT)
│   ├── cppApp.py                     # C++ RAG Q&A Streamlit app
│   └── streamlitcontrols.py          # Interactive Streamlit controls lab
├── ML/
│   ├── dataPreprocessing.ipynb       # Missing-value imputation (Data.csv)
│   ├── churnPreprocessing.ipynb      # Encoding & scaling (Churn_Modelling.csv)
│   ├── SLR/
│   │   ├── SLR.ipynb                 # Simple Linear Regression (Salary_Data.csv)
│   │   └── scoreSLR.ipynb            # Simple Linear Regression (score.csv)
│   └── MLR/
│       └── StartupsMLR.ipynb         # Multiple Linear Regression (50_Startups.csv)
├── rag/
│   ├── miniprojects/
│   │   └── miniproject1.ipynb        # Practice analytics notebook
│   ├── text-rag/
│   │   └── cppData.ipynb             # TextLoader + FAISS RAG notebook
│   └── pdf-rag/
│       └── pdfdata.ipynb             # PyPDFLoader + FAISS RAG notebook
├── data-analysis/
│   └── miniproject1.ipynb            # NumPy, Pandas & Matplotlib analysis
└── Resources/
    ├── AYN.pdf                       # Attention Is All You Need PDF
    ├── CppData.txt                   # C++ text corpus
    ├── Data.csv                      # Preprocessing sample dataset
    ├── Churn_Modelling.csv           # Bank churn dataset (10,000 rows)
    ├── Salary_Data.csv               # Experience vs Salary dataset
    ├── score.csv                     # Study Hours vs Scores dataset
    └── 50_Startups.csv               # Startup spend vs Profit dataset
```

---

## Tech Stack

| Layer | Libraries &amp; Tools |
|---|---|
| **UI & Apps** | `streamlit`, `pandas` |
| **Data & Plotting** | `numpy`, `pandas`, `matplotlib` |
| **Machine Learning** | `scikit-learn` (`SimpleImputer`, `ColumnTransformer`, `StandardScaler`, `LinearRegression`) |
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

Confirm the model is pulled locally:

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
