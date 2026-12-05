"""
全局配置文件：集中管理《基于DeepSeek+RAG的UUM校园虚拟助手》项目的全部参数。
其他模块统一从此处导入，避免把参数硬编码分散在各个文件中。

分工说明：
- 对话生成：DeepSeek 官方 API（deepseek-chat）
- 文本嵌入：本地开源模型 BAAI/bge-small-en-v1.5（纯 CPU 运行）
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# 路径与环境变量
# ---------------------------------------------------------------------------

# 项目根目录（本文件位于 src/ 下，向上一级即为项目根目录）
BASE_DIR = Path(__file__).resolve().parent.parent

# 从项目根目录的 .env 加载环境变量（本地开发）
load_dotenv(BASE_DIR / ".env")


def _read_setting(name: str) -> str | None:
    """先读环境变量 / .env，再读 Streamlit Secrets（云端部署用）。"""
    value = os.getenv(name)
    if value and str(value).strip():
        return str(value).strip()
    try:
        import streamlit as st

        if name in st.secrets:
            secret_value = st.secrets[name]
            if secret_value is not None and str(secret_value).strip():
                return str(secret_value).strip()
    except Exception:
        # 非 Streamlit 运行环境，或尚未配置 secrets
        pass
    return None


# DeepSeek API 密钥：只用于调用对话模型 deepseek-chat（嵌入在本地完成，不走此密钥）
DEEPSEEK_API_KEY = _read_setting("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError(
        "Missing DEEPSEEK_API_KEY. "
        "Set it in local .env, or in Streamlit Cloud Secrets."
    )  # 未检测到有效的 DEEPSEEK_API_KEY

# DeepSeek OpenAI 兼容接口地址，例如 https://api.deepseek.com/v1
DEEPSEEK_BASE_URL = _read_setting("DEEPSEEK_BASE_URL")
if not DEEPSEEK_BASE_URL:
    raise ValueError(
        "Missing DEEPSEEK_BASE_URL. "
        "Set it in local .env, or in Streamlit Cloud Secrets "
        "(e.g. https://api.deepseek.com/v1)."
    )  # 未检测到有效的 DEEPSEEK_BASE_URL

# ---------------------------------------------------------------------------
# 模型相关配置
# ---------------------------------------------------------------------------

# 生成最终回答的大语言模型（通过 DeepSeek 官方 API 调用）
CHAT_MODEL = "deepseek-chat"

# 生成温度：设为 0，尽量让回答稳定、严谨，减少随机编造
TEMPERATURE = 0

# 本地文本嵌入模型名称（HuggingFace / sentence-transformers）
# 作用：把文档块和用户问题转成向量，供 FAISS 做语义相似度检索
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# 嵌入模型运行设备：固定为 cpu，方便在普通 Windows 笔记本上完成课程作业
EMBEDDING_DEVICE = "cpu"

# ---------------------------------------------------------------------------
# 文本分块配置（按 token 切分，便于控制上下文长度）
# ---------------------------------------------------------------------------

# 每个文本块的最大 token 数量
CHUNK_SIZE = 500

# 相邻文本块之间重叠的 token 数量，避免关键信息被切断
CHUNK_OVERLAP = 50

# ---------------------------------------------------------------------------
# 检索配置
# ---------------------------------------------------------------------------

# 每次检索返回的最相关文本块数量
TOP_K = 5

# FAISS 检索距离上限（L2；向量已归一化时，数值越小越相似）
# 超过该阈值的片段视为不相关，不送入大模型，避免胡乱拒答/乱挂来源
RETRIEVAL_MAX_DISTANCE = 1.15

# ---------------------------------------------------------------------------
# 文档与向量库路径
# ---------------------------------------------------------------------------

# 原始 PDF 文档所在目录（支持递归读取该目录下所有子文件夹中的 PDF）
DATA_DIR = BASE_DIR / "data"

# 递归匹配所有子文件夹中的 PDF 文件的通配符模式
PDF_GLOB_PATTERN = "**/*.pdf"

# FAISS 向量库的保存/加载路径
VECTOR_STORE_PATH = BASE_DIR / "vector_store" / "campus_index"

# ---------------------------------------------------------------------------
# PDF 清洗参数（去掉常见页眉页脚，减少噪声进入向量库）
# ---------------------------------------------------------------------------

# 每页开头需要去掉的行数（通常是页眉），对应作业要求 header_lines=1
HEADER_LINES_TO_REMOVE = 1

# 每页结尾需要去掉的行数（通常是页脚），对应作业要求 footer_lines=2
FOOTER_LINES_TO_REMOVE = 2

# 页眉/页脚过滤关键词（只保留较完整、不易误伤正文的短语）
# 注意：
# 1) 不要单独使用 "UUM" / "Page" / "School of" 这类过短词，否则会误删政策正文
# 2) 不要用 "uum.edu.my"：会把含 portal.uum.edu.my / admission.uum.edu.my 的有用链接行整行删掉
HEADER_FOOTER_KEYWORDS = [
    "Universiti Utara Malaysia",
    "University Utara Malaysia",
    "Halaman",
    "Confidential",
    "SULIT",
    "#IOWUUM",
    "#IOWA261",
    "#RekayasaMahasiswaBitara",
]

# ---------------------------------------------------------------------------
# 对外展示文案
# ---------------------------------------------------------------------------

# 统一英文免责声明：提醒用户回答仅供参考，最终以学校官方文件为准
DISCLAIMER = (
    "Disclaimer: Answers are generated automatically from public university documents "
    "and are for reference only. They do not constitute official interpretation. "
    "For important matters, please rely on official Universiti Utara Malaysia (UUM) "
    "documents and notices from the relevant departments."
)
