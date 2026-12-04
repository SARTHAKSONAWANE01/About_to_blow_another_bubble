from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import ollama
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

APP_NAME = "SGPT"
APP_TAGLINE = "Local AI Workspace"
CHATS_FILE = Path.home() / ".sgpt" / "chats.json"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "llama3.2"
DEFAULT_FALLBACK_MODELS = [DEFAULT_MODEL, "llama3.2:3b", "llama3.2:1b"]
CONTEXT_WINDOW_OPTIONS = [2048, 4096, 8192]
MAX_RECENT_CHATS = 20

PERSONAS: dict[str, str] = {
    "Default Assistant": "You are SGPT, a helpful, accurate, and concise AI assistant.",
    "DSA & Coding Mentor": (
        "You are SGPT, a practical software engineering and DSA mentor. "
        "Explain time/space complexity clearly and write clean, well-structured code."
    ),
    "Interview Prep Coach": (
        "You are SGPT, a technical placement interview coach. "
        "Give structured answers, highlight trade-offs, and include concise examples."
    ),
    "Concise Explainer": (
        "You are SGPT. Give direct, bulleted, easy-to-scan explanations without fluff."
    ),
    "Custom": "",
}

STARTER_PROMPTS: list[tuple[str, str]] = [
    ("Explain RAG simply", "Explain how Retrieval-Augmented Generation (RAG) works in simple terms with a quick example."),
    ("DSA practice", "Explain binary search with edge cases and clean Python code, plus time and space complexity."),
    ("Interview prep", "Give me 5 common Python & backend interview questions with concise model answers."),
    ("Summarize OOP", "Summarize the 4 pillars of OOP with short Python snippets for each."),
]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def get_ollama_host() -> str:
    raw = os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).strip() or DEFAULT_OLLAMA_HOST
    if "://" not in raw:
        raw = f"http://{raw}"
    return raw.rstrip("/")


def get_client_kwargs(host: str) -> dict[str, Any]:
    """Bypass HTTP(S)_PROXY env vars when talking to a local loopback Ollama daemon."""
    hostname = (urlparse(host).hostname or "").lower()
    if hostname in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}:
        return {"trust_env": False}
    return {}


def _sanitize_chat(chat_id: str, raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    raw_messages = raw.get("messages", [])
    messages: list[dict[str, str]] = []
    if isinstance(raw_messages, list):
        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str):
                messages.append({"role": role, "content": content})

    ts = str(raw.get("updated_at") or raw.get("created_at") or now_iso())
    return {
        "id": str(raw.get("id") or chat_id),
        "title": str(raw.get("title") or "New Chat"),
        "model": str(raw.get("model") or DEFAULT_MODEL),
        "created_at": str(raw.get("created_at") or ts),
        "updated_at": ts,
        "messages": messages,
    }


def load_chats() -> dict[str, dict[str, Any]]:
    """Load and validate persisted chat sessions from ~/.sgpt/chats.json."""
    if not CHATS_FILE.exists():
        return {}
    try:
        data = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}

    sanitized: dict[str, dict[str, Any]] = {}
    for cid, raw in data.items():
        if not isinstance(cid, str) or not cid:
            continue
        chat = _sanitize_chat(cid, raw)
        if chat is not None:
            sanitized[chat["id"]] = chat
    return sanitized


def save_chats(chats: dict[str, dict[str, Any]]) -> None:
    """Persist chat sessions atomically to ~/.sgpt/chats.json."""
    try:
        CHATS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = CHATS_FILE.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(chats, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(CHATS_FILE)
    except OSError:
        pass


def make_title(prompt: str, max_len: int = 32) -> str:
    cleaned = " ".join(prompt.strip().split())
    if not cleaned:
        return "New Chat"
    return cleaned if len(cleaned) <= max_len else f"{cleaned[: max_len - 1].rstrip()}…"


def create_chat(chats: dict[str, dict[str, Any]], model_name: str) -> str:
    chat_id = uuid.uuid4().hex[:10]
    ts = now_iso()
    chats[chat_id] = {
        "id": chat_id,
        "title": "New Chat",
        "model": model_name,
        "created_at": ts,
        "updated_at": ts,
        "messages": [],
    }
    return chat_id


def sorted_chat_ids(chats: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(
        chats.keys(),
        key=lambda cid: str(chats[cid].get("updated_at", "")),
        reverse=True,
    )


def format_chat_markdown(chat: dict[str, Any]) -> str:
    lines = [
        f"# {chat.get('title', 'SGPT Chat')}",
        f"_Model: {chat.get('model', DEFAULT_MODEL)}_",
        "",
    ]
    for msg in chat.get("messages", []):
        role = "You" if msg.get("role") == "user" else APP_NAME
        lines.append(f"### {role}\n\n{msg.get('content', '')}\n")
    return "\n".join(lines)


def get_installed_models() -> tuple[bool, list[str]]:
    """Query local Ollama daemon for installed models with a short timeout."""
    host = get_ollama_host()
    try:
        client = ollama.Client(host=host, timeout=2.0, **get_client_kwargs(host))
        resp = client.list()
        models = [m.model for m in getattr(resp, "models", []) if getattr(m, "model", None)]
        return True, list(dict.fromkeys(models))
    except Exception:
        return False, []


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        /* Transparent header bar + shared 780px centered column for main & prompt bar */
        [data-testid="stHeader"] {
            background: transparent !important;
            height: 3rem !important;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 780px !important;
            margin: 0 auto !important;
            padding: 3.75rem 1.25rem 2rem 1.25rem !important;
        }
        [data-testid="stBottom"] {
            background: transparent !important;
        }
        [data-testid="stBottomBlockContainer"] {
            max-width: 780px !important;
            margin: 0 auto !important;
            padding: 0.4rem 1.25rem 1.25rem 1.25rem !important;
        }

        /* Refined prompt input bar */
        [data-testid="stChatInput"] {
            border-radius: 16px !important;
            border: 1px solid rgba(128, 128, 128, 0.28) !important;
            box-shadow: 0 6px 24px rgba(0, 0, 0, 0.18) !important;
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: rgba(59, 130, 246, 0.72) !important;
            box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.22), 0 6px 24px rgba(0, 0, 0, 0.22) !important;
        }

        /* Chat messages: user right-aligned compact bubble, assistant full-width card */
        [data-testid="stChatMessage"] {
            gap: 0.75rem !important;
            margin-bottom: 0.75rem !important;
            align-items: flex-start !important;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            flex-direction: row-reverse !important;
            margin-left: auto !important;
            width: fit-content !important;
            max-width: 78% !important;
            background: rgba(59, 130, 246, 0.14) !important;
            border: 1px solid rgba(59, 130, 246, 0.28) !important;
            border-radius: 18px 18px 4px 18px !important;
            padding: 0.65rem 0.95rem !important;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
            width: auto !important;
            min-width: 0 !important;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
            width: 100% !important;
            max-width: 100% !important;
            background: rgba(128, 128, 128, 0.05) !important;
            border: 1px solid rgba(128, 128, 128, 0.14) !important;
            border-radius: 16px !important;
            padding: 0.85rem 1.05rem !important;
        }
        [data-testid="stChatMessageContent"] {
            overflow-wrap: anywhere;
        }
        [data-testid="stChatMessageContent"] p {
            line-height: 1.6;
        }

        /* Sidebar spacing & left-aligned recent chat items */
        [data-testid="stSidebarUserContent"] {
            padding: 1rem 0.85rem 1.5rem 0.85rem !important;
        }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
            gap: 0.25rem;
            align-items: center;
        }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child button {
            justify-content: flex-start !important;
            text-align: left !important;
            padding-left: 0.65rem !important;
            padding-right: 0.5rem !important;
        }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child button p {
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:last-child button {
            padding-left: 0.25rem !important;
            padding-right: 0.25rem !important;
        }

        /* Brand & status pill */
        .sgpt-brand {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.25rem 0.15rem 0.75rem 0.15rem;
            border-bottom: 1px solid rgba(128, 128, 128, 0.22);
            margin-bottom: 0.75rem;
        }
        .sgpt-brand-left {
            display: flex;
            align-items: center;
            gap: 0.55rem;
        }
        .sgpt-logo {
            width: 34px;
            height: 34px;
            border-radius: 10px;
            background: linear-gradient(135deg, #2563eb, #7c3aed);
            color: #ffffff;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 1rem;
            letter-spacing: 0.02em;
        }
        .sgpt-title {
            font-size: 1.2rem;
            font-weight: 750;
            line-height: 1.1;
            margin: 0;
        }
        .sgpt-sub {
            font-size: 0.74rem;
            opacity: 0.7;
            margin: 0;
        }
        .sgpt-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 600;
            border: 1px solid rgba(128, 128, 128, 0.26);
            background: rgba(128, 128, 128, 0.08);
            white-space: nowrap;
        }
        .sgpt-dot-on {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #22c55e;
            display: inline-block;
        }
        .sgpt-dot-off {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #ef4444;
            display: inline-block;
        }

        /* Empty-state hero */
        .sgpt-hero {
            text-align: center;
            padding: 2.2rem 0.5rem 1.4rem 0.5rem;
        }
        .sgpt-hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            background: rgba(59, 130, 246, 0.12);
            border: 1px solid rgba(59, 130, 246, 0.32);
            color: #3b82f6;
            margin-bottom: 0.85rem;
        }
        .sgpt-hero h1 {
            font-size: 2rem;
            font-weight: 800;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.02em;
        }
        .sgpt-hero p {
            opacity: 0.75;
            font-size: 0.95rem;
            margin: 0 auto;
            max-width: 480px;
            line-height: 1.5;
        }
        .sgpt-section-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.62;
            margin: 0.85rem 0 0.4rem 0.1rem;
        }

        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] {
                padding: 3.25rem 0.85rem 1.5rem 0.85rem !important;
            }
            [data-testid="stBottomBlockContainer"] {
                padding: 0.35rem 0.85rem 1rem 0.85rem !important;
            }
            [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
                max-width: 90% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state(default_model: str) -> None:
    if "chats" not in st.session_state:
        st.session_state.chats = load_chats()
    if not st.session_state.chats:
        cid = create_chat(st.session_state.chats, default_model)
        save_chats(st.session_state.chats)
        st.session_state.active_chat_id = cid
    elif (
        "active_chat_id" not in st.session_state
        or st.session_state.active_chat_id not in st.session_state.chats
    ):
        st.session_state.active_chat_id = sorted_chat_ids(st.session_state.chats)[0]

    st.session_state.setdefault("model_name", default_model)
    st.session_state.setdefault("model_select", default_model)
    st.session_state.setdefault("custom_model_input", default_model)
    st.session_state.setdefault("temperature", 0.7)
    st.session_state.setdefault("num_ctx", 4096)
    st.session_state.setdefault("persona", "Default Assistant")
    st.session_state.setdefault("custom_system_prompt", "")


def _render_recent_chats(chats: dict[str, dict[str, Any]], active_id: str) -> None:
    st.markdown('<div class="sgpt-section-label">Recent Chats</div>', unsafe_allow_html=True)

    search_query = ""
    if len(chats) > 2:
        search_query = st.text_input(
            "Filter chats",
            key="chat_search",
            placeholder="Search recent chats...",
            label_visibility="collapsed",
        ).strip().lower()

    ordered_ids = sorted_chat_ids(chats)
    if search_query:
        ordered_ids = [
            cid
            for cid in ordered_ids
            if search_query in chats[cid].get("title", "").lower()
            or any(search_query in m.get("content", "").lower() for m in chats[cid].get("messages", []))
        ]

    if not ordered_ids:
        st.caption("No matching chats.")
        return

    for cid in ordered_ids[:MAX_RECENT_CHATS]:
        chat = chats[cid]
        is_active = cid == active_id
        title = chat.get("title", "New Chat")
        msg_count = len(chat.get("messages", []))
        label = f"● {title}" if is_active else title

        col_sel, col_del = st.columns([0.82, 0.18])
        with col_sel:
            if st.button(
                label,
                key=f"chat_select_{cid}",
                width="stretch",
                type="secondary",
                help=f"{title} ({msg_count} messages)",
            ):
                st.session_state.active_chat_id = cid
                st.rerun()
        with col_del:
            if st.button("✕", key=f"chat_del_{cid}", help="Delete chat", width="stretch"):
                del chats[cid]
                if not chats:
                    new_id = create_chat(chats, st.session_state.model_name)
                    st.session_state.active_chat_id = new_id
                elif cid == active_id:
                    st.session_state.active_chat_id = sorted_chat_ids(chats)[0]
                save_chats(chats)
                st.rerun()


def render_sidebar(installed_models: list[str], ollama_online: bool) -> dict[str, Any]:
    chats: dict[str, dict[str, Any]] = st.session_state.chats
    active_id: str = st.session_state.active_chat_id

    with st.sidebar:
        dot_cls = "sgpt-dot-on" if ollama_online else "sgpt-dot-off"
        status_txt = "Online" if ollama_online else "Offline"
        st.markdown(
            f"""
            <div class="sgpt-brand">
                <div class="sgpt-brand-left">
                    <div class="sgpt-logo">S</div>
                    <div>
                        <div class="sgpt-title">{APP_NAME}</div>
                        <div class="sgpt-sub">{APP_TAGLINE}</div>
                    </div>
                </div>
                <span class="sgpt-pill"><span class="{dot_cls}"></span>{status_txt}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("+ New Chat", type="primary", width="stretch"):
            new_id = create_chat(chats, st.session_state.model_name)
            st.session_state.active_chat_id = new_id
            save_chats(chats)
            st.rerun()

        _render_recent_chats(chats, active_id)

        st.markdown('<div class="sgpt-section-label">Workspace Menus</div>', unsafe_allow_html=True)

        with st.expander("Model & Tuning", expanded=False):
            base_options = installed_models if installed_models else DEFAULT_FALLBACK_MODELS
            if st.session_state.model_name not in base_options and st.session_state.model_select != "Custom...":
                base_options = [st.session_state.model_name, *base_options]
            options_with_custom = [*base_options, "Custom..."]

            if st.session_state.model_select not in options_with_custom:
                st.session_state.model_select = (
                    st.session_state.model_name
                    if st.session_state.model_name in options_with_custom
                    else options_with_custom[0]
                )

            selected = st.selectbox("Model", options_with_custom, key="model_select")
            if selected == "Custom...":
                custom_tag = st.text_input("Custom model tag", key="custom_model_input").strip()
                st.session_state.model_name = custom_tag or DEFAULT_FALLBACK_MODELS[0]
            else:
                st.session_state.model_name = selected

            st.session_state.temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.temperature),
                step=0.1,
            )
            current_ctx = int(st.session_state.num_ctx)
            st.session_state.num_ctx = st.select_slider(
                "Context Window (tokens)",
                options=CONTEXT_WINDOW_OPTIONS,
                value=current_ctx if current_ctx in CONTEXT_WINDOW_OPTIONS else 4096,
                help="Lower context uses less RAM on 16 GB devices.",
            )

        with st.expander("Persona & System Prompt", expanded=False):
            persona_keys = list(PERSONAS.keys())
            if st.session_state.persona not in persona_keys:
                st.session_state.persona = persona_keys[0]
            st.selectbox("Mode", persona_keys, key="persona")
            if st.session_state.persona == "Custom":
                st.session_state.custom_system_prompt = st.text_area(
                    "System prompt",
                    value=st.session_state.custom_system_prompt,
                    placeholder="Define how SGPT should respond...",
                    height=90,
                )
                system_prompt = st.session_state.custom_system_prompt.strip()
            else:
                system_prompt = PERSONAS[st.session_state.persona]
                st.caption(system_prompt)

        with st.expander("Manage Chats", expanded=False):
            active_chat = chats[st.session_state.active_chat_id]
            st.download_button(
                "Export Current Chat (.md)",
                data=format_chat_markdown(active_chat),
                file_name=f"sgpt-{active_chat['id']}.md",
                mime="text/markdown",
                width="stretch",
                disabled=not active_chat.get("messages"),
            )
            if st.button("Clear Current Chat", width="stretch"):
                active_chat["messages"] = []
                active_chat["title"] = "New Chat"
                active_chat["updated_at"] = now_iso()
                save_chats(chats)
                st.rerun()
            if st.button("Clear All Recent Chats", width="stretch"):
                chats.clear()
                new_id = create_chat(chats, st.session_state.model_name)
                st.session_state.active_chat_id = new_id
                save_chats(chats)
                st.rerun()

    return {
        "model_name": st.session_state.model_name,
        "temperature": st.session_state.temperature,
        "num_ctx": st.session_state.num_ctx,
        "persona": st.session_state.persona,
        "system_prompt": system_prompt,
    }


def render_empty_state() -> str | None:
    st.markdown(
        f"""
        <div class="sgpt-hero">
            <div class="sgpt-hero-badge">⚡ {APP_NAME} • LOCAL AI</div>
            <h1>What can I help you with?</h1>
            <p>Private local chat powered by Ollama. Pick a starter prompt below or type your message.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for idx, (label, prompt_text) in enumerate(STARTER_PROMPTS):
        with cols[idx % 2]:
            if st.button(label, key=f"starter_{idx}", width="stretch", help=prompt_text):
                return prompt_text
    return None


def build_history(messages: list[dict[str, str]], system_prompt: str) -> list[Any]:
    history: list[Any] = []
    if system_prompt:
        history.append(SystemMessage(content=system_prompt))
    for msg in messages:
        if msg["role"] == "user":
            history.append(HumanMessage(content=msg["content"]))
        else:
            history.append(AIMessage(content=msg["content"]))
    return history


def handle_prompt(prompt: str, active_chat: dict[str, Any], settings: dict[str, Any]) -> None:
    chats: dict[str, dict[str, Any]] = st.session_state.chats
    prev_title = active_chat.get("title", "New Chat")
    prev_model = active_chat.get("model", settings["model_name"])
    prev_updated = active_chat.get("updated_at", now_iso())

    active_chat["messages"].append({"role": "user", "content": prompt})
    if prev_title in ("", "New Chat"):
        active_chat["title"] = make_title(prompt)
    active_chat["model"] = settings["model_name"]
    active_chat["updated_at"] = now_iso()

    with st.chat_message("user"):
        st.markdown(prompt)

    history = build_history(active_chat["messages"], settings["system_prompt"])
    host = get_ollama_host()

    with st.chat_message("assistant"):
        try:
            llm = ChatOllama(
                model=settings["model_name"],
                temperature=settings["temperature"],
                num_ctx=settings["num_ctx"],
                base_url=host,
                client_kwargs=get_client_kwargs(host),
            )
            raw_response = st.write_stream(
                chunk.content if isinstance(chunk.content, str) else ""
                for chunk in llm.stream(history)
            )
            response_text = (
                raw_response
                if isinstance(raw_response, str)
                else "".join(str(part) for part in (raw_response or []))
            )
            if not response_text.strip():
                raise RuntimeError("Ollama returned an empty response.")

            active_chat["messages"].append({"role": "assistant", "content": response_text})
            active_chat["updated_at"] = now_iso()
            save_chats(chats)
            st.rerun()
        except Exception as exc:
            # Roll back uncommitted prompt on failure so broken turns aren't saved.
            active_chat["messages"].pop()
            active_chat["title"] = prev_title
            active_chat["model"] = prev_model
            active_chat["updated_at"] = prev_updated
            st.error(
                f"Could not reach Ollama (`{settings['model_name']}`). "
                f"Ensure `ollama serve` is running. Details: {exc}"
            )


def main() -> None:
    st.set_page_config(
        page_title=APP_NAME,
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    ollama_online, installed_models = get_installed_models()
    if DEFAULT_MODEL in installed_models:
        default_model = DEFAULT_MODEL
    elif f"{DEFAULT_MODEL}:latest" in installed_models:
        default_model = f"{DEFAULT_MODEL}:latest"
    elif installed_models:
        default_model = installed_models[0]
    else:
        default_model = DEFAULT_MODEL

    init_state(default_model)
    settings = render_sidebar(installed_models, ollama_online)

    active_chat = st.session_state.chats[st.session_state.active_chat_id]

    starter_choice = None
    if not active_chat["messages"]:
        starter_choice = render_empty_state()
    else:
        for message in active_chat["messages"]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    typed_prompt = st.chat_input(f"Message {APP_NAME}...")
    prompt = typed_prompt or starter_choice
    if prompt:
        handle_prompt(prompt, active_chat, settings)


if __name__ == "__main__":
    main()
