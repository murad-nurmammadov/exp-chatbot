from pathlib import Path

import gradio as gr
import httpx

API_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_DEBUG_MSG = (
    "_Send a message to see routing, expanded queries, and reranked sources._"
)


def _create_session() -> str:
    with httpx.Client(base_url=API_BASE_URL, timeout=15.0) as client:
        resp = client.post("/sessions")
        resp.raise_for_status()
        return resp.json()["session_id"]


def _list_sessions() -> list[dict]:
    with httpx.Client(base_url=API_BASE_URL, timeout=15.0) as client:
        resp = client.get("/sessions")
        resp.raise_for_status()
        return resp.json()


def _get_session(session_id: str) -> dict:
    with httpx.Client(base_url=API_BASE_URL, timeout=15.0) as client:
        resp = client.get(f"/sessions/{session_id}")
        resp.raise_for_status()
        return resp.json()


def _format_session_choices(sessions: list[dict]) -> list[tuple[str, str]]:
    """Build (display_label, session_id) tuples for gr.Radio."""
    choices: list[tuple[str, str]] = []
    for s in sessions:
        short_id = s["session_id"][:6]
        pdf_tag = f" ({len(s['files'])} PDF)" if s["files"] else ""
        label = f"{s['title']}{pdf_tag} [{short_id}]"
        choices.append((label, s["session_id"]))
    return choices


def _format_files_status(files: list[str]) -> str:
    if not files:
        return "No PDF uploaded in this session yet."
    file_list = ", ".join(f"`{name}`" for name in files)
    return f"**Indexed PDFs in this session:** {file_list}"


def init_app():
    """Called on page load: reuse newest session if one exists, else create one."""
    try:
        sessions = _list_sessions()
        if not sessions:
            session_id = _create_session()
            sessions = _list_sessions()
            detail = {"messages": [], "files": []}
        else:
            session_id = sessions[0]["session_id"]
            detail = _get_session(session_id)
    except httpx.HTTPError as exc:
        return (
            None,
            gr.update(choices=[], value=None),
            f"**Backend unreachable:** `{exc}` (start FastAPI and refresh)",
            [],
            "No PDF uploaded in this session yet.",
            DEFAULT_DEBUG_MSG,
        )

    choices = _format_session_choices(sessions)
    return (
        session_id,
        gr.update(choices=choices, value=session_id),
        f"**Active session:** `{session_id}`",
        detail["messages"],
        _format_files_status(detail["files"]),
        DEFAULT_DEBUG_MSG,
    )


def start_new_session():
    """Called when clicking 'New Session' in the sidebar."""
    session_id = _create_session()
    choices = _format_session_choices(_list_sessions())
    return (
        session_id,
        gr.update(choices=choices, value=session_id),
        f"**Active session:** `{session_id}`",
        [],
        "No PDF uploaded in this session yet.",
        DEFAULT_DEBUG_MSG,
    )


def switch_session(selected_id: str | None):
    """Called when user picks a different session in the sidebar."""
    if not selected_id:
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
        )

    detail = _get_session(selected_id)
    return (
        selected_id,
        f"**Active session:** `{selected_id}`",
        detail["messages"],
        _format_files_status(detail["files"]),
        DEFAULT_DEBUG_MSG,
    )


def upload_pdf(filepaths: list[str] | str | None, session_id: str | None):
    if not filepaths:
        return "No file selected.", gr.update()
    if not session_id:
        return "No active session—click **New Session** first.", gr.update()

    paths = [Path(p) for p in ([filepaths] if isinstance(filepaths, str) else filepaths)]
    results: list[str] = []

    with httpx.Client(base_url=API_BASE_URL, timeout=60.0) as client:
        for path in paths:
            with path.open("rb") as f:
                resp = client.post(
                    f"/sessions/{session_id}/documents",
                    files={"file": (path.name, f, "application/pdf")},
                )
            if resp.status_code != 200:
                results.append(f"- `{path.name}` failed ({resp.status_code}): {resp.text}")
            else:
                data = resp.json()
                results.append(f"- `{data['filename']}`: **{data['chunks_added']} chunks**")

    choices = _format_session_choices(_list_sessions())
    return "\n".join(results), gr.update(choices=choices, value=session_id)


def send_message(user_msg: str, history: list[dict], session_id: str | None):
    if not user_msg.strip():
        return "", history, gr.update(), gr.update(), session_id, gr.update()
    if not session_id:
        session_id = _create_session()

    with httpx.Client(base_url=API_BASE_URL, timeout=60.0) as client:
        resp = client.post(
            f"/sessions/{session_id}/chat",
            json={"message": user_msg},
        )

    if resp.status_code != 200:
        error_text = f"API Error ({resp.status_code}): {resp.text}"
        history = [
            *history,
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": error_text},
        ]
        return (
            "",
            history,
            error_text,
            gr.update(),
            session_id,
            f"**Active session:** `{session_id}`",
        )

    data = resp.json()
    history = [
        *history,
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": data["answer"]},
    ]

    lines = [f"**Used RAG:** `{data['used_rag']}`"]
    if data["expanded_queries"]:
        queries_md = "\n".join(f"- {q}" for q in data["expanded_queries"])
        lines.append(f"**Expanded Queries:**\n{queries_md}")
    if data["sources"]:
        sources_md = "\n".join(
            f"- `{s['filename']}` (p. {s['page']}) — score `{s['score']}`"
            for s in data["sources"]
        )
        lines.append(f"**Reranked Sources:**\n{sources_md}")

    debug_md = "\n\n".join(lines)
    # Refresh sidebar labels so auto-generated session title appears immediately
    choices = _format_session_choices(_list_sessions())
    return (
        "",
        history,
        debug_md,
        gr.update(choices=choices, value=session_id),
        session_id,
        f"**Active session:** `{session_id}`",
    )


with gr.Blocks(title="RAG Chatbot MVP") as demo:
    session_state = gr.State(value=None)

    with gr.Sidebar(label="Sessions"):
        new_session_btn = gr.Button("+ New Session", variant="primary")
        session_list = gr.Radio(
            label="Switch Session",
            choices=[],
            interactive=True,
        )

    gr.Markdown("# Session-Scoped RAG Chatbot MVP")
    session_banner = gr.Markdown("Starting session...")

    with gr.Row():
        with gr.Column(scale=1):
            pdf_upload = gr.File(
                label="Upload PDFs (scoped to this session)",
                file_types=[".pdf"],
                file_count="multiple",
                type="filepath",
            )
            upload_status = gr.Markdown("No PDF uploaded in this session yet.")
            gr.Markdown("### Last Turn Inspector")
            debug_panel = gr.Markdown(DEFAULT_DEBUG_MSG)

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(height=450)
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask a question...",
                    show_label=False,
                    scale=4,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)

    # Wire events
    demo.load(
        fn=init_app,
        outputs=[
            session_state,
            session_list,
            session_banner,
            chatbot,
            upload_status,
            debug_panel,
        ],
    )
    new_session_btn.click(
        fn=start_new_session,
        outputs=[
            session_state,
            session_list,
            session_banner,
            chatbot,
            upload_status,
            debug_panel,
        ],
    )
    # Use .input (user click only) rather than .change to avoid reload loops
    session_list.input(
        fn=switch_session,
        inputs=[session_list],
        outputs=[
            session_state,
            session_banner,
            chatbot,
            upload_status,
            debug_panel,
        ],
    )
    pdf_upload.upload(
        fn=upload_pdf,
        inputs=[pdf_upload, session_state],
        outputs=[upload_status, session_list],
    )
    send_btn.click(
        fn=send_message,
        inputs=[msg_input, chatbot, session_state],
        outputs=[
            msg_input,
            chatbot,
            debug_panel,
            session_list,
            session_state,
            session_banner,
        ],
    )
    msg_input.submit(
        fn=send_message,
        inputs=[msg_input, chatbot, session_state],
        outputs=[
            msg_input,
            chatbot,
            debug_panel,
            session_list,
            session_state,
            session_banner,
        ],
    )


if __name__ == "__main__":
    demo.launch()
