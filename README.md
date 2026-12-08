<div id="top" align="center">

<img src="./assets/hero-banner.svg" alt="About to blow another bubble Monochrome Banner" width="100%" />

<br/><br/>

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-18181B?style=flat-square&labelColor=09090B&logo=python&logoColor=FAFAFA)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Apps-18181B?style=flat-square&labelColor=09090B&logo=streamlit&logoColor=FAFAFA)](https://streamlit.io/)
[![Ollama](https://img.shields.io/badge/Ollama-llama3.2-18181B?style=flat-square&labelColor=09090B&logo=ollama&logoColor=FAFAFA)](https://ollama.com/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-18181B?style=flat-square&labelColor=09090B&logo=chainlink&logoColor=FAFAFA)](https://www.langchain.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-18181B?style=flat-square&labelColor=09090B&logo=scikitlearn&logoColor=FAFAFA)](https://scikit-learn.org/)

[Overview](#overview) • [Chatbot](#chatbot-interface) • [Architecture](#architecture) • [Modules](#modules) • [Quick Start](#quick-start) • [Structure](#project-structure)

</div>

---

## Overview

**About to blow another bubble** is a local **AI, Machine Learning, RAG, and Local GPT** engineering workspace built to run end-to-end on your own hardware without external LLM API keys:

- **Local GPT Interface (`SGPT`)** — Streaming conversational UI (`apps/app.py`) with Ollama model discovery, recent chat persistence, personas, and context-window tuning.
- **Retrieval-Augmented Generation (`rag/` & `apps/cppApp.py`)** — Text and PDF document ingestion, chunking, `all-MiniLM-L6-v2` embeddings, and `FAISS` vector retrieval.
- **Machine Learning Pipelines (`ml/`)** — Tabular preprocessing, feature encoding, scaling, Simple Linear Regression (`SLR`), and Multiple Linear Regression (`MLR`).
- **Data Analytics (`data-analysis/`)** — Exploratory tabular analytics and visualization using `NumPy`, `Pandas`, and `Matplotlib`.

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
| **Local Runtime** | Isolated `myenv/` (`Python 3.12+`) communicates with the local Ollama server over loopback HTTP without external API keys. | `OLLAMA_HOST=http://127.0.0.1:11434` (`trust_env=False` proxy bypass) |
| **SGPT Chat (`apps/app.py`)** | `st.chat_input()` → Persona + `HumanMessage`/`AIMessage` history → `ChatOllama.stream()` → `st.write_stream()` token render. | Port `8502` · Model `llama3.2:3b` · `num_ctx` (`2048`/`4096`/`8192`) · Persisted in `~/.sgpt/chats.json` (max `20` chats) |
| **RAG QA App (`apps/cppApp.py`)** | `TextLoader` (`CppData.txt`) → `RecursiveCharacterTextSplitter` → `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) → `FAISS` → `similarity_search()` → `OllamaLLM(llama3.2)`. | Port `8503` · `@st.cache_resource` DB &amp; LLM · `chunk_size=1000`, `chunk_overlap=200` |
| **RAG Notebooks (`rag/`)** | Loads [`CppData.txt`](./resources/CppData.txt) (`TextLoader`) or [`AYN.pdf`](./resources/AYN.pdf) (`PyPDFLoader`), chunks text, builds `FAISS` vector index, and runs similarity retrieval. | `all-MiniLM-L6-v2` via `sentence-transformers` + `faiss-cpu` |
| **ML Pipelines (`ml/`)** | Raw CSV ingestion (`resources/`) → `SimpleImputer(mean)` → `ColumnTransformer` (`OneHotEncoder` / `OrdinalEncoder`) → `train_test_split` (`80/20`) → `StandardScaler` (fit on train only) → `LinearRegression`. | `Data.csv`, `Churn_Modelling.csv` (`10k` rows), `Salary_Data.csv`, `score.csv`, `50_Startups.csv` |
| **Analytics (`data-analysis/`)** | Tabular `DataFrame` creation, `NumPy` row/column aggregations, grade classification, and `Matplotlib` bar plots. | `miniproject1.ipynb` (`Math`, `Science`, `English`) |

---

## Modules

| Area | Entry Point | Description |
|---|---|---|
| **SGPT Hybrid Hub** | [`apps/hub.py`](./apps/hub.py) | Unified workspace combining Ollama tool-calling chat (ML + C++ RAG) with an embedded visual app switcher (port `8500`). |
| **SGPT Local Chatbot** | [`apps/app.py`](./apps/app.py) | Streaming conversational UI with `ChatOllama`, live **UdyamSaathi** expression avatar + presets, model selector, personas, search, and persistent recent chats (port `8502`). |
| **C++ RAG QA Bot** | [`apps/cppApp.py`](./apps/cppApp.py) | Streamlit RAG Q&amp;A app over [`CppData.txt`](./resources/CppData.txt) using `FAISS`, `all-MiniLM-L6-v2`, and `OllamaLLM` (`llama3.2`) (port `8503`). |
| **Streamlit Controls** | [`apps/streamlitcontrols.py`](./apps/streamlitcontrols.py) | Interactive UI playground covering buttons, CSV upload (`pandas`), radio toggles, and `st.form` (port `8501`). |
| **Text RAG** | [`rag/text-rag/cppData.ipynb`](./rag/text-rag/cppData.ipynb) | Loads [`CppData.txt`](./resources/CppData.txt) with `TextLoader`, splits chunks, embeds via `all-MiniLM-L6-v2`, and queries `FAISS`. |
| **PDF RAG** | [`rag/pdf-rag/pdfdata.ipynb`](./rag/pdf-rag/pdfdata.ipynb) | PDF RAG notebook paired with [`AYN.pdf`](./resources/AYN.pdf) (*Attention Is All You Need*) using `PyPDFLoader` and `pypdf`. |
| **Data Preprocessing** | [`ml/preprocessing/dataPreprocessing.ipynb`](./ml/preprocessing/dataPreprocessing.ipynb) | Missing-value mean imputation (`SimpleImputer`), encoding, splitting, and scaling on [`Data.csv`](./resources/Data.csv). |
| **Churn Preprocessing** | [`ml/preprocessing/churnPreprocessing.ipynb`](./ml/preprocessing/churnPreprocessing.ipynb) | `OneHotEncoder` (`Geography`), `OrdinalEncoder` (`Gender`), train/test split, and `StandardScaler` on [`Churn_Modelling.csv`](./resources/Churn_Modelling.csv). |
| **Simple &amp; Polynomial Regression** | [`ml/regression/slr/SLR.ipynb`](./ml/regression/slr/SLR.ipynb) • [`ml/regression/linearregression.py`](./ml/regression/linearregression.py) • [`ml/regression/polynomial.py`](./ml/regression/polynomial.py) | `LinearRegression` and `PolynomialFeatures` models on [`Salary_Data.csv`](./resources/Salary_Data.csv), [`score.csv`](./resources/score.csv), and [`Polynomial_Salary_Data.csv`](./resources/Polynomial_Salary_Data.csv). |
| **Multiple Linear Regression** | [`ml/regression/mlr/StartupsMLR.ipynb`](./ml/regression/mlr/StartupsMLR.ipynb) | Multi-feature profit prediction on [`50_Startups.csv`](./resources/50_Startups.csv) with `OneHotEncoder` (`State`) and predicted vs. actual plots. |
| **Classification (Logistic Regression)** | [`Classification/LogisticRegression.ipynb`](./Classification/LogisticRegression.ipynb) • [`ml/logisticregression.py`](./ml/logisticregression.py) | Purchase prediction on [`Social_Network_Ads.csv`](./resources/Social_Network_Ads.csv) with `StandardScaler`, `LogisticRegression`, accuracy, and plots. |
| **Data Analysis** | [`data-analysis/`](./data-analysis) (`mallcustomer.ipynb`, `matplotpr1.ipynb`, `miniproject1.ipynb`, `miniproject2.ipynb`, `pandasM.ipynb`) | NumPy, Pandas, and Matplotlib exploratory analysis &amp; visualizations across [`Mall_Customers.csv`](./resources/Mall_Customers.csv) and tabular datasets. |
| **DSA Practice** | [`DSA/lb1.py`](./DSA/lb1.py) | Python array &amp; list problem-solving (rotation, majority element, move zeros, max consecutive ones). |

<details>
<summary><b>Module Details &amp; Key APIs</b></summary>

### 1. SGPT Local Chatbot — [`apps/app.py`](./apps/app.py)
- **Model &amp; Parameters:** Sidebar `st.selectbox("Model", ...)` (auto-detects local Ollama models, defaulting to `llama3.2:3b`), `st.slider("Temperature", ...)`, and `st.select_slider("Context Window (tokens)", [2048, 4096, 8192])`.
- **Personas &amp; Persistence:** Built-in &amp; custom system prompts plus recent chat history saved locally in `~/.sgpt/chats.json` with search and Markdown export.
- **Streaming:** `st.write_stream(llm.stream(...))` via `ChatOllama`.

### 2. C++ RAG QA Bot — [`apps/cppApp.py`](./apps/cppApp.py)
- **Cached Vector Store (`build_db`):** Loads `CppData.txt` with `TextLoader`, splits with `RecursiveCharacterTextSplitter`, embeds via `all-MiniLM-L6-v2`, and indexes in `FAISS`.
- **Grounded Generation (`get_llm`):** Queries `OllamaLLM(model="llama3.2")` with retrieved chunks and displays matching context in an expander.

### 3. Streamlit Controls Lab — [`apps/streamlitcontrols.py`](./apps/streamlitcontrols.py)
- **Widgets:** `st.text_input`, `st.button`, `st.radio`, and batched `st.form`.
- **CSV Upload:** `st.file_uploader("upload a csv", type="csv")` parsed with `pd.read_csv`.

### 4. Text &amp; PDF RAG — [`rag/text-rag/`](./rag/text-rag) &amp; [`rag/pdf-rag/`](./rag/pdf-rag)
- **Loaders:** `TextLoader` for plain text ([`resources/CppData.txt`](./resources/CppData.txt)) and `PyPDFLoader` (`pypdf`) for multi-page PDFs ([`resources/AYN.pdf`](./resources/AYN.pdf)).
- **Chunking &amp; Search:** `RecursiveCharacterTextSplitter` + `HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")` indexed into `FAISS.from_documents(...)`.

### 5. Machine Learning Notebooks — [`ml/`](./ml)
- **Preprocessing (`ml/preprocessing/`):** `SimpleImputer`, `ColumnTransformer`, `OneHotEncoder`, `OrdinalEncoder`, `train_test_split`, and `StandardScaler`.
- **Regression (`ml/regression/slr/` &amp; `ml/regression/mlr/`):** `LinearRegression().fit(...)` with custom predictions and `Matplotlib` visualizations across `Salary_Data.csv`, `score.csv`, and `50_Startups.csv`.

### 6. Tabular Data Analysis — [`data-analysis/miniproject1.ipynb`](./data-analysis/miniproject1.ipynb)
- Builds a scores `DataFrame` (`Math`, `Science`, `English`), computes averages and totals with `NumPy`, assigns grade tiers (`A`/`B`/`C`/`F`), and plots comparisons with `Matplotlib`.

</details>

---

## Quick Start

### 1. Create the virtual environment &amp; install dependencies

**macOS / Linux:**
```bash
python3 -m venv myenv
./myenv/bin/pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv myenv
.\myenv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\myenv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Start Ollama &amp; pull the local model

```bash
ollama serve
ollama pull llama3.2:3b
```

### 3. Run the Streamlit apps

**macOS / Linux:**
```bash
./myenv/bin/python -m streamlit run apps/hub.py --server.port 8500
./myenv/bin/python -m streamlit run apps/streamlitcontrols.py --server.port 8501
./myenv/bin/python -m streamlit run apps/app.py --server.port 8502
./myenv/bin/python -m streamlit run apps/cppApp.py --server.port 8503
```

**Windows (PowerShell):**
```powershell
.\myenv\Scripts\python.exe -m streamlit run apps/streamlitcontrols.py --server.port 8501
.\myenv\Scripts\python.exe -m streamlit run apps/app.py --server.port 8502
.\myenv\Scripts\python.exe -m streamlit run apps/cppApp.py --server.port 8503
```

### 4. Run the notebooks

Open any `.ipynb` file in VS Code (`ml/`, `rag/`, or `data-analysis/`) and select the `myenv` Python kernel.

---

## Project Structure

```text
Placement Prep 2026/
├── .gitignore
├── .vscode/
│   └── settings.json                 # VS Code / myenv interpreter config
├── pyrefly.toml                      # Pyrefly type-checker config (gitignored)
├── README.md
├── requirements.txt
├── myenv/                            # Local Python virtual environment (gitignored)
├── apps/
│   ├── hub.py                        # Hybrid Ollama tool-calling + visual app switcher
│   ├── app.py                        # SGPT streaming Ollama + LangChain chatbot
│   ├── cppApp.py                     # C++ RAG Q&A Streamlit app
│   └── streamlitcontrols.py          # Interactive Streamlit controls lab
├── assets/
│   ├── hero-banner.svg               # Minimal animated monochrome header
│   ├── chatbot-demo.svg              # Animated monochrome SGPT UI preview
│   ├── architecture-flow.svg         # Detailed animated monochrome architecture
│   └── avatars/
│       ├── udyamsaathi/              # 8 dynamic chatbot expression PNGs
│       └── presets/                  # Pre-recommended avatars (aria, byte, nova, spark)
├── Classification/
│   └── LogisticRegression.ipynb      # Logistic Regression notebook (Social_Network_Ads.csv)
├── DSA/
│   └── lb1.py                        # Array & list DSA practice
├── ml/
│   ├── logisticregression.py         # Logistic Regression Streamlit app
│   ├── preprocessing/
│   │   ├── dataPreprocessing.ipynb   # Missing-value imputation (Data.csv)
│   │   └── churnPreprocessing.ipynb  # Encoding & scaling (Churn_Modelling.csv)
│   └── regression/
│       ├── linearregression.py       # Simple Linear Regression Streamlit app
│       ├── polynomial.py             # Polynomial Regression Streamlit app
│       ├── slr/
│       │   ├── SLR.ipynb             # Simple Linear Regression (Salary_Data.csv)
│       │   └── scoreSLR.ipynb        # Simple Linear Regression (score.csv)
│       └── mlr/
│           └── StartupsMLR.ipynb     # Multiple Linear Regression (50_Startups.csv)
├── rag/
│   ├── text-rag/
│   │   └── cppData.ipynb             # TextLoader + FAISS RAG notebook
│   └── pdf-rag/
│       └── pdfdata.ipynb             # PyPDFLoader + FAISS RAG notebook
├── data-analysis/
│   ├── mallcustomer.ipynb            # Mall Customers Matplotlib analysis
│   ├── matplotpr1.ipynb              # Matplotlib chart fundamentals
│   ├── miniproject1.ipynb            # NumPy, Pandas & Matplotlib analysis
│   ├── miniproject2.ipynb            # NumPy student score analysis
│   └── pandasM.ipynb                 # Pandas DataFrame & aggregation practice
└── resources/
    ├── AYN.pdf                       # Attention Is All You Need PDF
    ├── CppData.txt                   # C++ text corpus
    ├── Data.csv                      # Preprocessing sample dataset
    ├── Churn_Modelling.csv           # Bank churn dataset (10,000 rows)
    ├── Mall_Customers.csv            # Mall customer segmentation dataset
    ├── Polynomial_Salary_Data.csv    # Non-linear salary curve dataset
    ├── Salary_Data.csv               # Experience vs Salary dataset
    ├── Social_Network_Ads.csv        # Age & Salary vs Purchased dataset
    ├── score.csv                     # Study Hours vs Scores dataset
    └── 50_Startups.csv               # Startup spend vs Profit dataset
```

---

## Tech Stack

| Layer | Libraries &amp; Tools |
|---|---|
| **UI &amp; Apps** | `streamlit`, `pandas` |
| **Data &amp; Plotting** | `numpy`, `pandas`, `matplotlib` |
| **Machine Learning** | `scikit-learn` (`SimpleImputer`, `ColumnTransformer`, `StandardScaler`, `LinearRegression`) |
| **LLM &amp; RAG** | `langchain`, `langchain-community`, `langchain-ollama`, `langchain-text-splitters`, `pypdf` |
| **Embeddings &amp; Vector DB** | `langchain-huggingface`, `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu` |
| **Local Inference** | `ollama` (`llama3.2:3b`) |

---

## Troubleshooting

<details>
<summary><b><code>Error connecting to Ollama: Connection refused</code></b></summary>

Ollama is not running on port `11434`. Start it in a terminal before sending messages:

```bash
ollama serve
```

</details>

<details>
<summary><b><code>404 model not found</code> in SGPT</b></summary>

Confirm the model is pulled locally:

```bash
ollama list
ollama pull llama3.2:3b
```

</details>

<details>
<summary><b>Broken <code>myenv</code> paths after renaming the root folder</b></summary>

If `myenv` was created before renaming your local folder to `About-to-blow-another-bubble`, recreate `myenv` cleanly inside the renamed folder:

```bash
# macOS / Linux
rm -rf myenv && python3 -m venv myenv && ./myenv/bin/pip install -r requirements.txt
```

```powershell
# Windows (PowerShell)
Remove-Item -Recurse -Force myenv
python -m venv myenv
.\myenv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\myenv\Scripts\python.exe -m pip install -r requirements.txt
```

</details>

<details>
<summary><b><code>ModuleNotFoundError</code> inside a notebook</b></summary>

Ensure VS Code's notebook kernel is set to `myenv`, then install dependencies via `pip install -r requirements.txt`.

</details>

---

<div align="center">

[Back to top](#top)

</div>
