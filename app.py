"""
Streamlit 演示界面：UUM Campus Virtual Assistant (RAG-based)
三栏布局：左侧导航 / 中间对话 / 右侧来源与状态（参考现代聊天产品信息架构）

运行方式（在项目根目录）：
    streamlit run app.py
"""

from __future__ import annotations

import html
import sys
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CHAT_MODEL, DATA_DIR, DISCLAIMER, EMBEDDING_MODEL, TOP_K  # noqa: E402
from rag_engine import get_rag_answer  # noqa: E402


# ---------------------------------------------------------------------------
# 页面配置与样式（校园青绿配色，避免默认紫色 AI 风）
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="UUM Campus Virtual Assistant",  # 浏览器标签
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&family=Fraunces:opsz,wght@9..144,600;700&display=swap');

      html, body, [class*="css"]  {
        font-family: "Source Sans 3", "Segoe UI", sans-serif;
      }
      .stApp {
        background: linear-gradient(180deg, #eef5f2 0%, #f7faf8 40%, #f4f6f8 100%);
      }
      [data-testid="stSidebar"] {
        background: #0f3d36;
        color: #ecf5f2;
      }
      [data-testid="stSidebar"] p,
      [data-testid="stSidebar"] span,
      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] h1,
      [data-testid="stSidebar"] h2,
      [data-testid="stSidebar"] h3,
      [data-testid="stSidebar"] h4 {
        color: #ecf5f2 !important;
      }
      /* 侧边栏所有按钮统一深绿底，避免历史对话出现白底 */
      [data-testid="stSidebar"] .stButton > button,
      [data-testid="stSidebar"] button[kind="secondary"],
      [data-testid="stSidebar"] button[kind="primary"],
      [data-testid="stSidebar"] button[data-testid="baseButton-secondary"],
      [data-testid="stSidebar"] button[data-testid="baseButton-primary"] {
        background: #1f6f5b !important;
        background-color: #1f6f5b !important;
        border: 1px solid #2f8f76 !important;
        color: #ffffff !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        box-shadow: none !important;
      }
      [data-testid="stSidebar"] .stButton > button:hover,
      [data-testid="stSidebar"] .stButton > button:focus,
      [data-testid="stSidebar"] .stButton > button:active {
        background: #25856e !important;
        background-color: #25856e !important;
        border-color: #3aa888 !important;
        color: #ffffff !important;
      }
      /* 当前选中的历史对话略亮一点，仍保持深绿系 */
      [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: #2a8f75 !important;
        border-color: #4ab892 !important;
      }
      .brand-title {
        font-family: "Fraunces", Georgia, serif;
        font-size: 1.35rem;
        font-weight: 700;
        line-height: 1.25;
        margin: 0.2rem 0 0.35rem 0;
        color: #ecf5f2;
      }
      .brand-sub {
        font-size: 0.85rem;
        opacity: 0.85;
        margin-bottom: 1rem;
      }
      .main-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
        margin-bottom: 0.75rem;
      }
      .main-header h1 {
        font-family: "Fraunces", Georgia, serif;
        font-size: 1.75rem;
        color: #12352f;
        margin: 0;
      }
      .main-header p {
        margin: 0.25rem 0 0 0;
        color: #4b635c;
      }
      .pill {
        display: inline-block;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        background: #e4f2ec;
        color: #1f6f5b;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid #c7e4d7;
      }
      .panel {
        background: #ffffff;
        border: 1px solid #d9e5df;
        border-radius: 18px;
        padding: 1rem 1.05rem;
        box-shadow: 0 8px 24px rgba(18, 53, 47, 0.05);
        margin-bottom: 0.85rem;
      }
      .panel h3 {
        margin: 0 0 0.55rem 0;
        font-size: 0.95rem;
        color: #12352f;
      }
      .status-ok {
        background: #e8f7ef;
        color: #1b6b45;
        border: 1px solid #bfe8cf;
        border-radius: 12px;
        padding: 0.55rem 0.7rem;
        font-size: 0.82rem;
        margin-bottom: 0.45rem;
      }
      .status-warn {
        background: #fff7e8;
        color: #8a5a12;
        border: 1px solid #f0d7a4;
        border-radius: 12px;
        padding: 0.55rem 0.7rem;
        font-size: 0.82rem;
        margin-bottom: 0.45rem;
      }
      .source-card {
        background: #f7fbf9;
        border: 1px solid #d7e6df;
        border-radius: 14px;
        padding: 0.7rem 0.75rem;
        margin-bottom: 0.55rem;
      }
      .source-card .meta {
        font-size: 0.78rem;
        color: #5f746d;
        margin-top: 0.25rem;
      }
      .source-card .preview {
        font-size: 0.82rem;
        color: #2b3f39;
        margin-top: 0.35rem;
        line-height: 1.4;
      }
      .disclaimer-box {
        margin-top: 0.6rem;
        padding: 0.7rem 0.85rem;
        border-radius: 12px;
        background: #f3f6f5;
        color: #5a6b65;
        font-size: 0.76rem;
        line-height: 1.45;
        border: 1px dashed #c9d7d1;
      }
      div[data-testid="stChatMessage"] {
        background: transparent;
      }
      .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 会话与辅助
# ---------------------------------------------------------------------------

SAMPLE_QUESTIONS = [
    "How do new international students log in to the portal?",  # 新生如何登录门户
    "What are the do's and don'ts for new mobility students?",  # 交换生注意事项
    "Where can I find the academic handbook?",  # 学术手册在哪里
    "What should I know about industrial training?",  # 实习相关
]


def list_data_files() -> list[str]:
    """列出 data 目录（含所有子文件夹）中的全部文件名，供侧边栏说明展示。"""
    if not DATA_DIR.exists():
        return []
    files = sorted(
        p.name for p in DATA_DIR.rglob("*") if p.is_file()
    )
    return files


def strip_disclaimer(text: str) -> str:
    """聊天气泡里去掉免责声明，避免与底部声明重复。"""
    return (text or "").replace(DISCLAIMER, "").strip()


def welcome_message(text: str | None = None) -> dict:
    """生成一条助手欢迎消息。"""
    return {
        "role": "assistant",
        "content": text
        or (
            "Hello! I am the UUM Campus Virtual Assistant. "  # 欢迎语
            "Ask me about official campus policies and guidelines. "
            "Try a sample question from the left sidebar."
        ),
        "sources": [],
        "show_sources": False,
    }


def make_chat_session(title: str = "New chat") -> dict:
    """创建一条可保存/切换的对话会话。"""
    return {
        "id": str(uuid.uuid4()),
        "title": title,  # 侧边栏显示的标题（通常取首个用户问题）
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "messages": [welcome_message()],
        "latest_sources": [],
        "latest_query": "",
        "latest_status": "Ready for your question.",  # 等待提问
    }


def sync_active_chat_to_store() -> None:
    """把当前界面上的对话写回 chat_sessions，避免切换时丢失。"""
    active_id = st.session_state.get("active_chat_id")
    if not active_id:
        return
    for chat in st.session_state.chat_sessions:
        if chat["id"] == active_id:
            chat["messages"] = list(st.session_state.messages)
            chat["latest_sources"] = list(st.session_state.latest_sources)
            chat["latest_query"] = st.session_state.latest_query
            chat["latest_status"] = st.session_state.latest_status
            # 用第一条用户问题作为历史标题，方便识别
            for msg in chat["messages"]:
                if msg.get("role") == "user" and str(msg.get("content", "")).strip():
                    title = str(msg["content"]).strip().replace("\n", " ")
                    chat["title"] = title[:48] + ("..." if len(title) > 48 else "")
                    break
            break


def load_chat_session(chat_id: str) -> None:
    """切换到指定历史对话。"""
    sync_active_chat_to_store()
    for chat in st.session_state.chat_sessions:
        if chat["id"] == chat_id:
            st.session_state.active_chat_id = chat_id
            st.session_state.messages = list(chat["messages"])
            st.session_state.latest_sources = list(chat.get("latest_sources") or [])
            st.session_state.latest_query = chat.get("latest_query") or ""
            st.session_state.latest_status = chat.get("latest_status") or "Ready for your question."
            break


def start_new_chat() -> None:
    """保存当前对话到历史，并开启新对话。"""
    sync_active_chat_to_store()
    # 若当前对话还没有任何用户提问，就不重复新建空会话
    has_user_turn = any(m.get("role") == "user" for m in st.session_state.messages)
    if has_user_turn or not st.session_state.chat_sessions:
        new_chat = make_chat_session()
        st.session_state.chat_sessions.insert(0, new_chat)
        st.session_state.active_chat_id = new_chat["id"]
        st.session_state.messages = list(new_chat["messages"])
        st.session_state.latest_sources = []
        st.session_state.latest_query = ""
        st.session_state.latest_status = "Ready for your question."
    else:
        # 已是空对话：只重置欢迎语
        st.session_state.messages = [
            welcome_message(
                "New chat started. Ask about UUM official policies and guidelines."  # 新对话
            )
        ]
        st.session_state.latest_sources = []
        st.session_state.latest_query = ""
        st.session_state.latest_status = "Ready for your question."
        sync_active_chat_to_store()


def init_session_state() -> None:
    """初始化多会话聊天历史与右侧面板状态。"""
    if "chat_sessions" not in st.session_state:
        first = make_chat_session("Current chat")
        st.session_state.chat_sessions = [first]
        st.session_state.active_chat_id = first["id"]
        st.session_state.messages = list(first["messages"])
        st.session_state.latest_sources = []
        st.session_state.latest_status = "Ready for your question."  # 等待提问
        st.session_state.latest_query = ""
    if "messages" not in st.session_state:
        st.session_state.messages = [welcome_message()]
    if "latest_sources" not in st.session_state:
        st.session_state.latest_sources = []
    if "latest_status" not in st.session_state:
        st.session_state.latest_status = "Ready for your question."
    if "latest_query" not in st.session_state:
        st.session_state.latest_query = ""
    if "active_chat_id" not in st.session_state and st.session_state.chat_sessions:
        st.session_state.active_chat_id = st.session_state.chat_sessions[0]["id"]


def render_source_panel(sources: list[dict], query: str, status: str) -> None:
    """右侧信息面板：模型信息、检索状态、来源卡片。"""
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Assistant stack")  # 技术栈说明
    st.markdown(
        f'<span class="pill">Chat: {html.escape(CHAT_MODEL)}</span>&nbsp;'
        f'<span class="pill">Embed: BGE-small</span>&nbsp;'
        f'<span class="pill">Top-K: {TOP_K}</span>',
        unsafe_allow_html=True,
    )
    st.caption(f"Local embedding model: `{EMBEDDING_MODEL}`")  # 本地嵌入模型
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Process status")  # 处理状态
    if query:
        st.markdown(
            f'<div class="status-ok">Searched for: {html.escape(query)}</div>',
            unsafe_allow_html=True,
        )
    css = "status-ok" if sources else "status-warn"
    st.markdown(
        f'<div class="{css}">{html.escape(status)}</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Sources for latest answer")  # 最近一次回答的来源
    if not sources:
        st.caption("No grounded sources for this turn.")  # 本轮无可靠来源
    else:
        for i, item in enumerate(sources, start=1):
            source = html.escape(str(item.get("source", "unknown")))
            page = html.escape(str(item.get("page", "N/A")))
            score = item.get("score", "")
            preview = html.escape(str(item.get("preview", "")))
            score_txt = f" · distance {score}" if score != "" else ""
            st.markdown(
                f"""
                <div class="source-card">
                  <strong>[{i}] {source}</strong>
                  <div class="meta">Page {page}{score_txt}</div>
                  <div class="preview">{preview}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        f'<div class="disclaimer-box">{html.escape(DISCLAIMER)}</div>',  # 免责声明
        unsafe_allow_html=True,
    )


def render_chat_history() -> None:
    """中间栏回放聊天记录。"""
    for message in st.session_state.messages:
        with st.chat_message(message.get("role", "assistant")):
            st.markdown(message.get("content", ""))


def run_query(user_query: str) -> None:
    """执行一轮提问：更新历史、调用 RAG、刷新右侧面板，并同步到会话列表。"""
    st.session_state.messages.append(
        {"role": "user", "content": user_query, "sources": [], "show_sources": False}
    )

    with st.spinner("Retrieving official documents and generating an answer..."):  # 检索并生成
        answer, sources = get_rag_answer(user_query)

    display_answer = strip_disclaimer(answer)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": display_answer,
            "sources": sources,
            "show_sources": True,
        }
    )
    st.session_state.latest_sources = sources
    st.session_state.latest_query = user_query
    if sources:
        st.session_state.latest_status = (
            f"Successfully grounded answer with {len(sources)} source(s)."  # 已用来源生成回答
        )
    else:
        st.session_state.latest_status = (
            "No sufficiently relevant official excerpt was found."  # 未找到足够相关的官方片段
        )
    sync_active_chat_to_store()  # 立刻写入历史会话，侧边栏可看见


# ---------------------------------------------------------------------------
# 主界面
# ---------------------------------------------------------------------------

def main() -> None:
    init_session_state()

    # 左侧：品牌 + 新对话 + 示例问题
    with st.sidebar:
        st.markdown('<div class="brand-title">UUM Campus Assistant</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="brand-sub">RAG · DeepSeek chat · local BGE retrieval</div>',  # 技术简介
            unsafe_allow_html=True,
        )
        if st.button("+ Start new chat", use_container_width=True):  # 开始新对话
            start_new_chat()
            st.rerun()

        st.markdown("#### Chat history")  # 历史对话列表
        history_chats = [
            c
            for c in st.session_state.chat_sessions
            if any(m.get("role") == "user" for m in c.get("messages", []))
        ]
        if not history_chats:
            st.caption("No past chats yet. Ask a question to start.")  # 还没有历史
        else:
            for chat in history_chats:
                is_active = chat["id"] == st.session_state.active_chat_id
                label = ("● " if is_active else "○ ") + chat.get("title", "Chat")
                if st.button(
                    label,
                    key=f"history_{chat['id']}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                    help=f"Opened at {chat.get('created_at', '')}",  # 创建时间
                ):
                    load_chat_session(chat["id"])
                    st.rerun()

        st.markdown("#### Sample questions")  # 示例问题
        for q in SAMPLE_QUESTIONS:
            if st.button(q, key=f"sample_{q}", use_container_width=True):
                run_query(q)
                st.rerun()

        st.markdown("#### Tips")  # 使用提示
        st.caption(
            "Ask in English about handbook, login, FAQ, industrial training, "
            "exam guidelines, and other topics covered by the uploaded PDFs. "
            "Use Chat history to reopen earlier conversations."  # 可用历史对话切换
        )

        st.markdown("#### Source files")  # 引用文件说明
        st.caption("Files referenced by the system:")  # 文件列表导语
        data_files = list_data_files()
        if not data_files:
            st.caption("（暂无文件）")  # data 目录为空
        else:
            file_lines = "\n".join(f"{i}. {name}" for i, name in enumerate(data_files, start=1))
            st.markdown(
                f'<div style="font-size:0.78rem; line-height:1.45; opacity:0.92; '
                f'white-space:pre-wrap;">{html.escape(file_lines)}</div>',
                unsafe_allow_html=True,
            )

    # 中间对话 + 右侧来源
    col_chat, col_info = st.columns([1.55, 1], gap="large")

    with col_chat:
        st.markdown(
            """
            <div class="main-header">
              <div>
                <h1>UUM Campus Virtual Assistant (RAG-based)</h1>
                <p>Answers are grounded in retrieved UUM official documents.</p>
              </div>
              <div><span class="pill">Demo mode</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_chat_history()

        user_query = st.chat_input("Ask a question about UUM policies...")  # 输入框
        if user_query:
            run_query(user_query)
            st.rerun()

    with col_info:
        render_source_panel(
            st.session_state.latest_sources,
            st.session_state.latest_query,
            st.session_state.latest_status,
        )


if __name__ == "__main__":
    main()
