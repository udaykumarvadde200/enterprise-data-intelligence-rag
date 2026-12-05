import os
import uuid

import requests
import streamlit as st
import streamlit.components.v1 as components

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Enterprise Knowledge Intelligence",
    page_icon="🧠",
    layout="wide",
)

st.title("Enterprise Knowledge Intelligence")
st.caption(
    "Ask questions across your enterprise documents and structured data."
)


def auth_headers() -> dict[str, str]:
    token = st.session_state.get("access_token")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def api_get(path: str, **kwargs):
    headers = {**auth_headers(), **kwargs.pop("headers", {})}
    return requests.get(
        f"{API_BASE_URL}{path}",
        headers=headers,
        timeout=kwargs.pop("timeout", 10),
        **kwargs,
    )


def api_post(path: str, **kwargs):
    headers = {**auth_headers(), **kwargs.pop("headers", {})}
    kwargs.setdefault("timeout", 180)
    return requests.post(
        f"{API_BASE_URL}{path}",
        headers=headers,
        **kwargs,
    )

def get_error_message(exc: Exception) -> str:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        try:
            detail = exc.response.json().get("detail")
            if detail:
                return str(detail)
        except ValueError:
            pass
    return str(exc)


def render_sources(result: dict):
    sources = result.get("sources", [])

    # Hybrid workflow stores document evidence inside result["rag"].
    if not sources and isinstance(result.get("rag"), dict):
        sources = result["rag"].get("sources", [])

    if not sources:
        return

    with st.expander(f"Document sources ({len(sources)})"):
        for source in sources:
            source_id = source.get("id", "Source")
            filename = source.get("source", "Unknown source")
            page = source.get("page")
            location = f"{filename}, page {page}" if page else filename

            st.markdown(f"**[{source_id}] {location}**")
            content = source.get("content", "")
            if content:
                st.write(content)


def render_result(result: dict):
    if not result:
        return

    route = result.get("route")
    if route:
        st.caption(f"Processing route: `{route}`")

    render_sources(result)

    # Display the structured SQL portion of hybrid responses separately.
    sql_part = result.get("sql")
    if isinstance(sql_part, dict):
        with st.expander("Database query results"):
            st.write(sql_part.get("answer", "No database answer returned."))
            details = sql_part.get("result", {})
            if details.get("sql"):
                st.code(details["sql"], language="sql")

    error = result.get("error")
    if error:
        st.warning(str(error))


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "access_token" not in st.session_state:
    st.session_state.access_token = None

if "auth_user_id" not in st.session_state:
    st.session_state.auth_user_id = "local-user"

if "auth_role" not in st.session_state:
    st.session_state.auth_role = "analyst"

# Capture Supabase OAuth implicit-flow #access_token=... from URL hash after Google redirect.
if not st.session_state.access_token:
    oauth_token = st.query_params.get("supabase_access_token")
    if oauth_token:
        try:
            session_resp = requests.post(
                f"{API_BASE_URL}/auth/supabase/session",
                json={"access_token": oauth_token},
                timeout=10,
            )
            session_resp.raise_for_status()
            session_payload = session_resp.json()
            st.session_state.access_token = session_payload["access_token"]
            st.session_state.auth_user_id = session_payload["user_id"]
            st.session_state.auth_role = session_payload["role"]
            st.query_params.clear()
            st.rerun()
        except requests.RequestException as exc:
            st.sidebar.error(
                f"Google sign-in verification failed: {get_error_message(exc)}"
            )
            st.query_params.clear()
    else:
        components.html(
            """
            <script>
            (function() {
                const hash = window.parent.location.hash || "";
                if (hash.includes("access_token=")) {
                    const params = new URLSearchParams(hash.substring(1));
                    const token = params.get("access_token");
                    if (token) {
                        const url = new URL(window.parent.location.href);
                        url.hash = "";
                        url.searchParams.set("supabase_access_token", token);
                        window.parent.location.replace(url.toString());
                    }
                }
            })();
            </script>
            """,
            height=0,
        )

# Sidebar: connection status, uploads, and document inventory.
with st.sidebar:
    st.header("Workspace")

    if st.button("＋ New conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    try:
        health = api_get("/health")
        health.raise_for_status()
        st.success("API connected")
    except requests.RequestException:
        st.error("API unavailable")
        st.caption("Start FastAPI in the other terminal.")

    st.divider()
    st.subheader("Account")
    if st.session_state.access_token:
        st.info(
            f"Signed in as **{st.session_state.auth_user_id}** "
            f"(`{st.session_state.auth_role}`)"
        )
        if st.session_state.auth_role == "admin":
            with st.expander("Provision user (Admin)"):
                new_uid = st.text_input("New User ID", key="admin_new_uid")
                new_pw = st.text_input(
                    "Password (min 8 chars)",
                    type="password",
                    key="admin_new_pw",
                )
                new_role = st.selectbox(
                    "Role",
                    options=["viewer", "analyst", "hr", "finance", "admin"],
                    key="admin_new_role",
                )
                if st.button("Create user", use_container_width=True):
                    try:
                        resp = api_post(
                            "/auth/users",
                            json={
                                "user_id": new_uid.strip(),
                                "password": new_pw,
                                "role": new_role,
                            },
                            timeout=10,
                        )
                        resp.raise_for_status()
                        st.success(
                            f"Created {resp.json()['user_id']} ({resp.json()['role']})."
                        )
                    except requests.RequestException as exc:
                        st.error(f"Create user failed: {get_error_message(exc)}")

        if st.button("Sign out", use_container_width=True):
            st.session_state.access_token = None
            st.rerun()
    else:
        auth_cfg = {"supabase_enabled": False, "google_oauth_url": None}
        try:
            cfg_resp = requests.get(f"{API_BASE_URL}/auth/config", timeout=5)
            if cfg_resp.ok:
                auth_cfg = cfg_resp.json()
        except requests.RequestException:
            pass

        if auth_cfg.get("supabase_enabled") and auth_cfg.get("google_oauth_url"):
            st.link_button(
                "Continue with Google (Gmail)",
                auth_cfg["google_oauth_url"],
                use_container_width=True,
            )

            sb_login_tab, sb_signup_tab, local_tab = st.tabs(
                ["Supabase", "Sign up", "Local"]
            )
            with sb_login_tab:
                sb_email = st.text_input("Email", key="sb_login_email")
                sb_pw = st.text_input(
                    "Password",
                    type="password",
                    key="sb_login_pw",
                )
                if st.button("Sign in with Supabase", use_container_width=True):
                    try:
                        resp = requests.post(
                            f"{API_BASE_URL}/auth/supabase/login",
                            json={
                                "email": sb_email.strip(),
                                "password": sb_pw,
                            },
                            timeout=15,
                        )
                        resp.raise_for_status()
                        payload = resp.json()
                        st.session_state.access_token = payload["access_token"]
                        st.session_state.auth_user_id = payload["user_id"]
                        st.session_state.auth_role = payload["role"]
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(f"Sign in failed: {get_error_message(exc)}")

            with sb_signup_tab:
                sb_reg_email = st.text_input("Email", key="sb_reg_email")
                sb_reg_pw = st.text_input(
                    "Password (min 6 chars)",
                    type="password",
                    key="sb_reg_pw",
                )
                if st.button("Create Supabase account", use_container_width=True):
                    try:
                        resp = requests.post(
                            f"{API_BASE_URL}/auth/supabase/signup",
                            json={
                                "email": sb_reg_email.strip(),
                                "password": sb_reg_pw,
                            },
                            timeout=15,
                        )
                        resp.raise_for_status()
                        payload = resp.json()
                        if payload.get("confirmation_required"):
                            st.success(
                                "Account created. Check your email to confirm, then sign in."
                            )
                        else:
                            st.session_state.access_token = payload["access_token"]
                            st.session_state.auth_user_id = payload["user_id"]
                            st.session_state.auth_role = payload["role"]
                            st.rerun()
                    except requests.RequestException as exc:
                        st.error(f"Sign up failed: {get_error_message(exc)}")

            with local_tab:
                login_uid = st.text_input("User ID", key="login_user_id")
                login_pw = st.text_input(
                    "Password",
                    type="password",
                    key="login_password",
                )
                if st.button("Sign in (Local)", use_container_width=True):
                    try:
                        resp = requests.post(
                            f"{API_BASE_URL}/auth/login",
                            json={
                                "user_id": login_uid.strip(),
                                "password": login_pw,
                            },
                            timeout=10,
                        )
                        resp.raise_for_status()
                        payload = resp.json()
                        st.session_state.access_token = payload["access_token"]
                        st.session_state.auth_user_id = payload["user_id"]
                        st.session_state.auth_role = payload["role"]
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(f"Sign in failed: {get_error_message(exc)}")
        else:
            st.caption(
                "Set `SUPABASE_URL` & `SUPABASE_ANON_KEY` in `.env` to enable Google / Supabase Sign-In."
            )
            sign_in_tab, register_tab = st.tabs(["Sign in", "Create account"])
            with sign_in_tab:
                login_uid = st.text_input(
                    "User ID",
                    value="",
                    key="login_user_id",
                )
                login_pw = st.text_input(
                    "Password",
                    type="password",
                    key="login_password",
                )
                if st.button("Sign in", use_container_width=True):
                    try:
                        resp = requests.post(
                            f"{API_BASE_URL}/auth/login",
                            json={
                                "user_id": login_uid.strip(),
                                "password": login_pw,
                            },
                            timeout=10,
                        )
                        resp.raise_for_status()
                        payload = resp.json()
                        st.session_state.access_token = payload["access_token"]
                        st.session_state.auth_user_id = payload["user_id"]
                        st.session_state.auth_role = payload["role"]
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(f"Sign in failed: {get_error_message(exc)}")

            with register_tab:
                reg_uid = st.text_input("User ID", key="reg_user_id")
                reg_pw = st.text_input(
                    "Password (min 8 chars)",
                    type="password",
                    key="reg_password",
                )
                if st.button("Create account", use_container_width=True):
                    try:
                        resp = requests.post(
                            f"{API_BASE_URL}/auth/register",
                            json={
                                "user_id": reg_uid.strip(),
                                "password": reg_pw,
                            },
                            timeout=10,
                        )
                        resp.raise_for_status()
                        payload = resp.json()
                        st.session_state.access_token = payload["access_token"]
                        st.session_state.auth_user_id = payload["user_id"]
                        st.session_state.auth_role = payload["role"]
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(f"Registration failed: {get_error_message(exc)}")

    st.divider()
    st.subheader("Upload knowledge")

    uploaded_file = st.file_uploader(
        "Choose a PDF or TXT file",
        type=["pdf", "txt"],
        help="Maximum file size: 15 MiB.",
    )

    if st.button(
        "Upload document",
        disabled=uploaded_file is None,
        use_container_width=True,
    ):
        try:
            response = api_post(
                "/documents/upload",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type or "application/octet-stream",
                    )
                },
                timeout=30,
            )
            response.raise_for_status()
            st.success(response.json()["message"])
        except requests.RequestException as exc:
            st.error(f"Upload failed: {get_error_message(exc)}")

    st.divider()
    st.subheader("Document library")

    try:
        response = api_get("/documents")
        response.raise_for_status()
        document_data = response.json()
        st.caption(f"{document_data['count']} supported document(s)")

        for document in document_data["documents"]:
            size_kb = document["size_bytes"] / 1024
            st.text(f"{document['filename']} · {size_kb:.1f} KB")

    except requests.RequestException as exc:
        if (
            isinstance(exc, requests.HTTPError)
            and exc.response is not None
            and exc.response.status_code == 401
        ):
            st.warning("Sign in required to view authorized documents.")
        else:
            st.caption("Document list unavailable until the API connects.")

    st.divider()
    st.caption("Local development · Ollama-powered RAG")


# Main area: conversation history.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_result(message.get("result", {}))

question = st.chat_input("Ask about a policy, document, customer, or order...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge and preparing an answer..."):
            try:
                response = api_post(
                    "/ask",
                    json={
                        "question": question,
                        "thread_id": st.session_state.thread_id,
                    },
                )
                response.raise_for_status()
                payload = response.json()

                answer = payload.get("answer", "No answer returned.")
                result = payload.get("result", {})

                st.markdown(answer)
                render_result(result)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "result": result,
                    }
                )

            except requests.RequestException as exc:
                message = (
                    "I couldn't reach the backend or process this question. "
                    f"{get_error_message(exc)}"
                )
                st.error(message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": message, "result": {}}
                )