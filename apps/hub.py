from __future__ import annotations

import base64
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import numpy as np
import ollama
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
RESOURCES_DIR = ROOT_DIR / "resources"
AVATARS_DIR = ROOT_DIR / "assets" / "avatars"

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "llama3.2"

EXPRESSION_META: dict[str, dict[str, str]] = {
    "idle": {"label": "Ready", "color": "#3b82f6", "emoji": "🙂"},
    "happy": {"label": "Happy", "color": "#22c55e", "emoji": "😄"},
    "talking": {"label": "Speaking", "color": "#6366f1", "emoji": "💬"},
    "thinking": {"label": "Thinking", "color": "#8b5cf6", "emoji": "🤔"},
    "success": {"label": "Success", "color": "#10b981", "emoji": "✅"},
    "celebration": {"label": "Celebrating", "color": "#f59e0b", "emoji": "🎉"},
    "warning": {"label": "Caution", "color": "#f97316", "emoji": "⚠️"},
    "error": {"label": "Error", "color": "#ef4444", "emoji": "❌"},
}

UDYAMSAATHI_EXPRESSIONS: dict[str, str] = {
    "idle": "idle.png",
    "happy": "happy.png",
    "talking": "talking.png",
    "thinking": "thinking.png",
    "success": "success.png",
    "celebration": "Celebration.png",
    "warning": "warning.png",
    "error": "error.png",
}

AVATAR_PRESETS: dict[str, dict[str, Any]] = {
    "udyamsaathi": {
        "name": "UdyamSaathi",
        "subtitle": "8 live expressions",
        "dir": AVATARS_DIR / "udyamsaathi",
        "expressions": UDYAMSAATHI_EXPRESSIONS,
    },
    "nova": {"name": "Nova", "subtitle": "Futuristic AI bot", "image": AVATARS_DIR / "presets" / "nova.png"},
    "aria": {"name": "Aria", "subtitle": "Tech mentor", "image": AVATARS_DIR / "presets" / "aria.png"},
    "spark": {"name": "Spark", "subtitle": "Minimal cyber orb", "image": AVATARS_DIR / "presets" / "spark.png"},
    "byte": {"name": "Byte", "subtitle": "Study companion owl", "image": AVATARS_DIR / "presets" / "byte.png"},
}

STANDALONE_APPS: dict[str, dict[str, Any]] = {
    "SGPT Chatbot": {"script": ROOT_DIR / "apps" / "app.py", "port": 8501, "desc": "Original SGPT streaming Ollama chat"},
    "C++ RAG QA Bot": {"script": ROOT_DIR / "apps" / "cppApp.py", "port": 8502, "desc": "FAISS + Ollama C++ Q&A"},
    "Simple Linear Regression": {"script": ROOT_DIR / "ml" / "regression" / "linearregression.py", "port": 8503, "desc": "Salary prediction (SLR)"},
    "Polynomial Regression": {"script": ROOT_DIR / "ml" / "regression" / "polynomial.py", "port": 8504, "desc": "Non-linear salary curve"},
    "Logistic Regression": {"script": ROOT_DIR / "ml" / "logisticregression.py", "port": 8505, "desc": "Social Network Ads purchase prediction"},
}

STARTER_PROMPTS: list[tuple[str, str]] = [
    ("Linear Salary (5.5 yrs)", "Predict salary for 5.5 years of experience using linear regression."),
    ("Polynomial Salary (6 yrs)", "Predict salary for 6 years of experience using polynomial regression degree 3."),
    ("Ad Purchase (Age 35, 87k)", "Will a 35-year-old with estimated salary 87000 purchase? Use logistic regression."),
    ("C++ RAG: Pointers", "Search my C++ notes and explain pointers simply."),
]


def get_ollama_host() -> str:
    raw = os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).strip() or DEFAULT_OLLAMA_HOST
    return (raw if "://" in raw else f"http://{raw}").rstrip("/")


def get_client_kwargs(host: str) -> dict[str, Any]:
    hostname = (urlparse(host).hostname or "").lower()
    return {"trust_env": False} if hostname in {"127.0.0.1", "localhost", "::1", "0.0.0.0"} else {}


def get_installed_models() -> tuple[bool, list[str]]:
    host = get_ollama_host()
    try:
        client = ollama.Client(host=host, timeout=2.0, **get_client_kwargs(host))
        resp = client.list()
        models = [m.model for m in getattr(resp, "models", []) if getattr(m, "model", None)]
        return True, list(dict.fromkeys(models))
    except Exception:
        return False, []


def get_avatar_path(avatar_id: str, mood: str = "idle") -> Path:
    preset = AVATAR_PRESETS.get(avatar_id) or AVATAR_PRESETS["udyamsaathi"]
    expressions = preset.get("expressions")
    if isinstance(expressions, dict):
        candidate = Path(preset["dir"]) / (expressions.get(mood) or expressions["idle"])
        return candidate if candidate.exists() else Path(preset["dir"]) / "idle.png"
    return Path(preset["image"])


@st.cache_data(show_spinner=False)
def get_avatar_data_uri(path_str: str) -> str:
    encoded = base64.b64encode(Path(path_str).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_face_html(avatar_id: str, mood: str, size: int = 84) -> str:
    preset = AVATAR_PRESETS.get(avatar_id) or AVATAR_PRESETS["udyamsaathi"]
    meta = EXPRESSION_META.get(mood, EXPRESSION_META["idle"])
    uri = get_avatar_data_uri(str(get_avatar_path(avatar_id, mood)))
    color = meta["color"]
    return (
        f'<div style="display:flex;flex-direction:column;align-items:center;text-align:center;gap:6px;padding:6px 0;">'
        f'  <div style="width:{size}px;height:{size}px;border-radius:50%;border:3px solid {color};'
        f'box-shadow:0 0 0 4px {color}22;padding:3px;background:#fff;overflow:hidden;">'
        f'    <img src="{uri}" style="width:100%;height:100%;border-radius:50%;object-fit:cover;display:block;" />'
        f'  </div>'
        f'  <div style="font-weight:700;font-size:0.9rem;">{preset["name"]}</div>'
        f'  <span style="font-size:0.72rem;font-weight:600;color:{color};border:1px solid {color}44;'
        f'background:{color}18;padding:2px 8px;border-radius:999px;">{meta["emoji"]} {meta["label"]}</span>'
        f'</div>'
    )


@st.cache_resource(show_spinner=False)
def _load_linear_model() -> tuple[LinearRegression, pd.DataFrame]:
    df = pd.read_csv(RESOURCES_DIR / "Salary_Data.csv")
    x_train, _, y_train, _ = train_test_split(df[["YearsExperience"]], df["Salary"], test_size=0.2, random_state=42)
    model = LinearRegression().fit(x_train, y_train)
    return model, df


@st.cache_resource(show_spinner=False)
def _load_poly_model(degree: int) -> tuple[PolynomialFeatures, LinearRegression, pd.DataFrame]:
    df = pd.read_csv(RESOURCES_DIR / "Polynomial_Salary_Data.csv")
    x_train, _, y_train, _ = train_test_split(df[["YearsExperience"]], df["Salary"], test_size=0.2, random_state=42)
    poly = PolynomialFeatures(degree=degree)
    model = LinearRegression().fit(poly.fit_transform(x_train), y_train)
    return poly, model, df


@st.cache_resource(show_spinner=False)
def _load_logistic_model() -> tuple[StandardScaler, LogisticRegression, float, pd.DataFrame]:
    df = pd.read_csv(RESOURCES_DIR / "Social_Network_Ads.csv")
    x_train, x_test, y_train, y_test = train_test_split(
        df[["Age", "EstimatedSalary"]].values, df["Purchased"].values, test_size=0.25, random_state=0
    )
    sc = StandardScaler()
    x_train_s = sc.fit_transform(x_train)
    clf = LogisticRegression(random_state=0).fit(x_train_s, y_train)
    acc = float(accuracy_score(y_test, clf.predict(sc.transform(x_test))))
    return sc, clf, acc, df


@st.cache_resource(show_spinner="Indexing C++ notes for RAG...")
def _load_cpp_vectorstore() -> FAISS:
    docs = TextLoader(str(RESOURCES_DIR / "CppData.txt"), encoding="utf-8").load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_documents(chunks, embeddings)


def _plot_regression(df: pd.DataFrame, x_curve: np.ndarray, y_curve: np.ndarray, xp: float, yp: float, title: str) -> Any:
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    ax.scatter(df["YearsExperience"], df["Salary"], color="#3b82f6", label="Dataset")
    ax.plot(x_curve, y_curve, color="#ef4444", linewidth=2, label="Fitted Model")
    ax.scatter([xp], [yp], color="#10b981", s=90, zorder=5, label=f"Prediction ({xp}y -> {yp:,.0f})")
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def _build_tools(pending_figures: list[Any]) -> list[Any]:
    @tool
    def predict_linear_salary(years_experience: float) -> str:
        """Predict salary from years of experience using Simple Linear Regression (Salary_Data.csv)."""
        model, df = _load_linear_model()
        pred = float(model.predict(pd.DataFrame({"YearsExperience": [years_experience]}))[0])
        xs = np.linspace(float(df["YearsExperience"].min()), float(df["YearsExperience"].max()), 50)
        ys = model.predict(pd.DataFrame({"YearsExperience": xs}))
        pending_figures.append(_plot_regression(df, xs, ys, years_experience, pred, "Simple Linear Regression"))
        return f"Predicted salary for {years_experience} years (Linear Regression): {pred:,.2f}"

    @tool
    def predict_polynomial_salary(years_experience: float, degree: int = 3) -> str:
        """Predict salary from years of experience using Polynomial Regression (degree 1-10)."""
        deg = max(1, min(10, int(degree)))
        poly, model, df = _load_poly_model(deg)
        pred = float(model.predict(poly.transform(pd.DataFrame({"YearsExperience": [years_experience]})))[0])
        xs = np.linspace(float(df["YearsExperience"].min()), float(df["YearsExperience"].max()), 100)
        ys = model.predict(poly.transform(pd.DataFrame({"YearsExperience": xs})))
        pending_figures.append(_plot_regression(df, xs, ys, years_experience, pred, f"Polynomial Regression (Degree {deg})"))
        return f"Predicted salary for {years_experience} years (Polynomial degree {deg}): {pred:,.2f}"

    @tool
    def predict_ad_purchase(age: int, estimated_salary: float) -> str:
        """Predict if a user will purchase (1) or not (0) from age and estimated salary using Logistic Regression."""
        sc, clf, acc, df = _load_logistic_model()
        scaled = sc.transform([[age, estimated_salary]])
        pred = int(clf.predict(scaled)[0])
        prob = float(clf.predict_proba(scaled)[0][1])

        fig, ax = plt.subplots(figsize=(5.5, 3.3))
        ax.scatter(df["Age"], df["EstimatedSalary"], c=df["Purchased"], cmap="coolwarm", alpha=0.65)
        ax.scatter([age], [estimated_salary], color="#10b981", s=110, edgecolor="black", label="Query")
        ax.set_xlabel("Age")
        ax.set_ylabel("Estimated Salary")
        ax.set_title("Logistic Regression (Social Network Ads)")
        ax.legend()
        fig.tight_layout()
        pending_figures.append(fig)

        label = "Purchased (1)" if pred == 1 else "Not Purchased (0)"
        return f"Prediction: {label} | Purchase probability: {prob * 100:.1f}% | Test accuracy: {acc * 100:.1f}%"

    @tool
    def ask_cpp_notes(question: str) -> str:
        """Search CppData.txt via FAISS vector search to answer C++ questions."""
        db = _load_cpp_vectorstore()
        docs = db.similarity_search(question, k=3)
        return "\n\n---\n\n".join(d.page_content for d in docs)

    return [predict_linear_salary, predict_polynomial_salary, predict_ad_purchase, ask_cpp_notes]


def _is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _ensure_app_running(app_key: str) -> int:
    cfg = STANDALONE_APPS[app_key]
    port = int(cfg["port"])
    if _is_port_open(port):
        return port
    procs: dict[str, subprocess.Popen[bytes]] = st.session_state.setdefault("child_procs", {})
    proc = procs.get(app_key)
    if proc is None or proc.poll() is not None:
        procs[app_key] = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", str(cfg["script"]), "--server.port", str(port), "--server.headless", "true"],
            cwd=str(ROOT_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(25):
            if _is_port_open(port):
                break
            time.sleep(0.25)
    return port


def _stop_app(app_key: str) -> None:
    procs: dict[str, subprocess.Popen[bytes]] = st.session_state.get("child_procs", {})
    proc = procs.pop(app_key, None)
    if proc is not None and proc.poll() is None:
        proc.terminate()


def _init_state(default_model: str) -> None:
    st.session_state.setdefault("hub_messages", [])
    st.session_state.setdefault("hub_model", default_model)
    st.session_state.setdefault("hub_avatar", "udyamsaathi")
    st.session_state.setdefault("hub_mood", "idle")


def _run_chat_turn(prompt: str, model_name: str, avatar_id: str, face_slot: Any) -> None:
    st.session_state.hub_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    face_slot.markdown(render_face_html(avatar_id, "thinking"), unsafe_allow_html=True)
    pending_figures: list[Any] = []
    tools = _build_tools(pending_figures)
    tool_map = {t.name: t for t in tools}

    system_msg = SystemMessage(
        content=(
            "You are SGPT Hub, a helpful local AI assistant powered by Ollama. "
            "Use the provided tools whenever the user asks for salary prediction (linear or polynomial), "
            "Social Network Ads purchase prediction (logistic regression), or C++ notes lookup (RAG). "
            "Otherwise answer directly and concisely."
        )
    )
    history: list[Any] = [system_msg]
    for m in st.session_state.hub_messages:
        history.append(HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"]))

    host = get_ollama_host()
    with st.chat_message("assistant", avatar=str(get_avatar_path(avatar_id, "talking"))):
        try:
            llm = ChatOllama(model=model_name, temperature=0.3, base_url=host, client_kwargs=get_client_kwargs(host))
            llm_with_tools = llm.bind_tools(tools)
            ai_msg = llm_with_tools.invoke(history)

            face_slot.markdown(render_face_html(avatar_id, "talking"), unsafe_allow_html=True)

            if getattr(ai_msg, "tool_calls", None):
                history.append(ai_msg)
                for call in ai_msg.tool_calls:
                    t_name = call["name"]
                    t_args = call.get("args", {})
                    result = tool_map[t_name].invoke(t_args) if t_name in tool_map else f"Unknown tool: {t_name}"
                    history.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
                final_msg = llm.invoke(history)
                reply = str(final_msg.content)
                mood = "success"
            else:
                reply = str(ai_msg.content)
                mood = "happy"

            st.markdown(reply)
            for fig in pending_figures:
                st.pyplot(fig)

            st.session_state.hub_mood = mood
            st.session_state.hub_messages.append(
                {"role": "assistant", "content": reply, "mood": mood, "figures": pending_figures}
            )
            face_slot.markdown(render_face_html(avatar_id, mood), unsafe_allow_html=True)
        except Exception as exc:
            st.session_state.hub_mood = "error"
            face_slot.markdown(render_face_html(avatar_id, "error"), unsafe_allow_html=True)
            st.error(f"Ollama error (`{model_name}`): {exc}")


def main() -> None:
    st.set_page_config(page_title="SGPT Hub — Unified AI & ML Workspace", page_icon="⚡", layout="wide")

    ollama_online, models = get_installed_models()
    default_model = DEFAULT_MODEL if DEFAULT_MODEL in models else (models[0] if models else DEFAULT_MODEL)
    _init_state(default_model)

    with st.sidebar:
        st.title("⚡ SGPT Hybrid Hub")
        st.caption("Ollama: " + ("🟢 Online" if ollama_online else "🔴 Offline (`ollama serve`)"))
        face_slot = st.empty()
        display_mood = "warning" if not ollama_online else st.session_state.hub_mood
        face_slot.markdown(render_face_html(st.session_state.hub_avatar, display_mood), unsafe_allow_html=True)

        preset_ids = list(AVATAR_PRESETS.keys())
        chosen_avatar = st.selectbox(
            "Chatbot Avatar",
            preset_ids,
            index=preset_ids.index(st.session_state.hub_avatar),
            format_func=lambda k: f"{AVATAR_PRESETS[k]['name']} — {AVATAR_PRESETS[k]['subtitle']}",
        )
        if chosen_avatar != st.session_state.hub_avatar:
            st.session_state.hub_avatar = chosen_avatar
            st.rerun()

        model_options = models or [DEFAULT_MODEL]
        st.session_state.hub_model = st.selectbox(
            "Ollama Model",
            model_options,
            index=model_options.index(st.session_state.hub_model) if st.session_state.hub_model in model_options else 0,
        )
        if st.button("Clear Chat", width="stretch"):
            st.session_state.hub_messages = []
            st.session_state.hub_mood = "idle"
            st.rerun()

    tab_chat, tab_apps = st.tabs(["🤖 Unified Ollama Chatbot", "🧩 Visual App Switcher"])

    with tab_chat:
        starter_choice = None
        if not st.session_state.hub_messages:
            st.subheader("Ask Ollama or trigger any ML / RAG project from chat")
            cols = st.columns(2)
            for idx, (label, text) in enumerate(STARTER_PROMPTS):
                with cols[idx % 2]:
                    if st.button(label, key=f"hub_starter_{idx}", width="stretch"):
                        starter_choice = text
        else:
            for msg in st.session_state.hub_messages:
                if msg["role"] == "assistant":
                    av = str(get_avatar_path(st.session_state.hub_avatar, msg.get("mood", "happy")))
                    with st.chat_message("assistant", avatar=av):
                        st.markdown(msg["content"])
                        for fig in msg.get("figures", []):
                            st.pyplot(fig)
                else:
                    with st.chat_message("user"):
                        st.markdown(msg["content"])

        typed = st.chat_input("Ask anything, or predict salary / ad purchase / C++ RAG...")
        prompt = typed or starter_choice
        if prompt:
            _run_chat_turn(prompt, st.session_state.hub_model, st.session_state.hub_avatar, face_slot)

    with tab_apps:
        app_names = list(STANDALONE_APPS.keys())
        selected_app = st.selectbox(
            "Select Existing Project UI (untouched original code)",
            app_names,
            format_func=lambda k: f"{k} — {STANDALONE_APPS[k]['desc']} (:{STANDALONE_APPS[k]['port']})",
        )
        port = int(STANDALONE_APPS[selected_app]["port"])
        running = _is_port_open(port)

        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            if st.button("Launch / Open App", type="primary", width="stretch"):
                _ensure_app_running(selected_app)
                st.rerun()
        with c2:
            if st.button("Stop App", disabled=not running, width="stretch"):
                _stop_app(selected_app)
                st.rerun()
        with c3:
            st.markdown(
                f"Status: **{'🟢 Running' if running else '⚪ Stopped'}** · "
                f"[Open http://localhost:{port}](http://localhost:{port})"
            )

        if running:
            components.iframe(f"http://localhost:{port}", height=760, scrolling=True)
        else:
            st.info(f"Click **Launch / Open App** to start `{STANDALONE_APPS[selected_app]['script'].name}` on port {port}.")


if __name__ == "__main__":
    main()
