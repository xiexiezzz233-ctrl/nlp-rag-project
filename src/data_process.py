"""
数据处理脚本：把 data 目录下的 UUM 官方 PDF 政策文档
自动完成「读取 → 清洗 → 分块 → 向量化 → 存入本地 FAISS」全流程。

嵌入使用本地开源模型 BAAI/bge-small-en-v1.5（CPU），不调用任何远程嵌入 API。

运行方式（在项目根目录）：
    python src/data_process.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# 保证从项目根目录运行时，也能找到同目录下的 config.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL,
    FOOTER_LINES_TO_REMOVE,
    HEADER_FOOTER_KEYWORDS,
    HEADER_LINES_TO_REMOVE,
    PDF_GLOB_PATTERN,
    VECTOR_STORE_PATH,
)

# 清洗后字符数少于此阈值的页面视为空白页，跳过入库
MIN_PAGE_CHARS = 50


# ---------------------------------------------------------------------------
# 1. 批量发现 PDF
# ---------------------------------------------------------------------------

def find_pdf_files() -> list[Path]:
    """
    递归遍历 DATA_DIR 及其所有子文件夹，收集全部 PDF 路径。
    使用 config 中的 PDF_GLOB_PATTERN（默认 **/*.pdf），无需手动逐个指定文件。
    """
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Document directory not found: {DATA_DIR}. "  # 未找到文档目录
            "Please create the data folder and add UUM policy PDFs first."  # 请先创建 data 并放入政策 PDF
        )

    pdf_files = sorted(DATA_DIR.glob(PDF_GLOB_PATTERN))
    pdf_files = [p for p in pdf_files if p.is_file()]
    return pdf_files


# ---------------------------------------------------------------------------
# 2. 文本清洗流水线（严格按作业要求的顺序执行）
# ---------------------------------------------------------------------------

def remove_header_footer_lines(text: str) -> str:
    """
    第一步：按固定行数裁剪每页首尾，去掉页眉页脚。
    行数来自 config（HEADER_LINES_TO_REMOVE / FOOTER_LINES_TO_REMOVE）。
    """
    lines = text.splitlines()
    min_needed = HEADER_LINES_TO_REMOVE + FOOTER_LINES_TO_REMOVE
    if len(lines) <= min_needed:
        return text

    start = HEADER_LINES_TO_REMOVE
    end = len(lines) - FOOTER_LINES_TO_REMOVE
    return "\n".join(lines[start:end])


def filter_keyword_lines(text: str) -> str:
    """
    第二步：整行过滤。
    若某一行包含 config 中的页眉/页脚关键词，整行删除，减少检索噪声。
    """
    keywords = [kw.strip() for kw in HEADER_FOOTER_KEYWORDS if kw.strip()]
    kept_lines = []
    for line in text.splitlines():
        lower_line = line.lower()
        if any(kw.lower() in lower_line for kw in keywords):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines)


def remove_page_number_lines(text: str) -> str:
    """
    第三步：用正则清除单独占一行的页码。
    常见形式：Page 3、-5-、2/10、纯数字行等。
    """
    patterns = [
        re.compile(r"^\s*page\s*\d+(\s*(of|/)\s*\d+)?\s*$", re.IGNORECASE),
        re.compile(r"^\s*halaman\s*\d+\s*$", re.IGNORECASE),
        re.compile(r"^\s*-\s*\d+\s*-\s*$"),
        re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
        re.compile(r"^\s*\d+\s*$"),
    ]

    kept_lines = []
    for line in text.splitlines():
        if any(pattern.match(line) for pattern in patterns):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines)


def remove_pdf_glyph_noise(text: str) -> str:
    """
    去掉社交媒体 PDF 里常见的乱码字形（emoji 抽取失败后的 Hangul/私用区字符）。
    这些噪声会污染向量，也会让来源预览很难读。
    保留：英文、数字、常用标点、换行、以及 URL 需要的符号。
    """
    # 私用区、Hangul、绝大多数非拉丁字母 → 空格（UUM 官方政策正文为英文）
    text = re.sub(r"[\u1100-\u11FF\u3130-\u318F\uAC00-\uD7AF]", " ", text)
    text = re.sub(r"[\uE000-\uF8FF]", " ", text)
    # 保留基本拉丁 + Latin-1 补充 + 常见标点；去掉其余怪异符号
    text = re.sub(r"[^\t\n\r\x20-\x7E\u00A0-\u00FF]", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def clean_basic_format(text: str) -> str:
    """
    第四步：基础格式清理，同时保留段落结构。
    - 去掉制表符、行尾空格
    - 把连续多个空行压缩为单个空行（保留段落之间的换行）
    政策条款依赖换行表达结构，绝不能把全文挤成一团。
    """
    text = text.replace("\t", " ")
    lines = [line.rstrip() for line in text.splitlines()]
    text = "\n".join(lines)
    # 连续空行压缩为「一个空行」，即保留段落分隔
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fix_english_hyphenation(text: str) -> str:
    """
    第五步：修复英文断词，例如 stud-\\nent → student。
    避免一个完整单词被拆成无意义碎片，影响语义检索。
    """
    return re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)


def clean_page_text(raw_text: str) -> str:
    """按固定顺序执行完整清洗流水线。"""
    text = remove_header_footer_lines(raw_text)
    text = filter_keyword_lines(text)
    text = remove_page_number_lines(text)
    text = remove_pdf_glyph_noise(text)  # 去 emoji 乱码，避免污染检索
    text = clean_basic_format(text)
    text = fix_english_hyphenation(text)
    text = clean_basic_format(text)
    return text


def is_mostly_empty(text: str) -> bool:
    """清洗后内容过短（<50 字符）视为空白页，跳过入库。"""
    return len(text.strip()) < MIN_PAGE_CHARS


# ---------------------------------------------------------------------------
# 3. 读取 PDF 并清洗
# ---------------------------------------------------------------------------

def load_and_clean_pdf(pdf_path: Path) -> list[Document]:
    """
    使用 LangChain 的 PyPDFLoader 按页读取 PDF。
    每一页保留「来源文件名」和「页码」，方便问答时溯源。
    """
    print(f"\nProcessing file: {pdf_path.name}")  # 正在处理的文件名

    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    print(f"  - Total pages: {len(pages)}")  # 页数

    cleaned_docs: list[Document] = []
    skipped_empty = 0

    for page in pages:
        raw_page_index = page.metadata.get("page", 0)
        page_number = int(raw_page_index) + 1

        cleaned_text = clean_page_text(page.page_content or "")
        if is_mostly_empty(cleaned_text):
            skipped_empty += 1
            continue

        cleaned_docs.append(
            Document(
                page_content=cleaned_text,
                metadata={
                    "source": pdf_path.name,
                    "page": page_number,
                    "source_path": str(pdf_path.relative_to(DATA_DIR)),
                },
            )
        )

    print(
        f"  - Valid pages: {len(cleaned_docs)}, "  # 有效页
        f"skipped empty/short pages: {skipped_empty}"  # 跳过空白/过短页
    )
    return cleaned_docs


def load_all_documents() -> list[Document]:
    """遍历全部 PDF，汇总清洗后的文档页。"""
    pdf_files = find_pdf_files()
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found under {DATA_DIR} or its subfolders."  # 未找到任何 PDF
        )

    print(f"Found {len(pdf_files)} PDF file(s). Starting batch processing...")  # 发现 PDF，开始批量处理

    all_docs: list[Document] = []
    for pdf_path in pdf_files:
        all_docs.extend(load_and_clean_pdf(pdf_path))

    print(f"\nAll files processed. Total valid pages: {len(all_docs)}")  # 全部处理完毕，有效页合计
    return all_docs


# ---------------------------------------------------------------------------
# 4. 文本分块（tiktoken + RecursiveCharacterTextSplitter）
# ---------------------------------------------------------------------------

def split_documents(documents: list[Document]) -> list[Document]:
    """
    用 tiktoken 统计 token，按 RecursiveCharacterTextSplitter 分块。
    优先按段落拆分，尽量保证 UUM 政策条款语义完整。
    """
    if not documents:
        raise ValueError(
            "No documents available for splitting. "  # 没有可分块的文档
            "Please check whether the PDFs are readable or cleaning is too strict."
        )

    # DeepSeek / BGE 都可用通用 cl100k_base 近似统计 token 长度
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )

    chunks = text_splitter.split_documents(documents)
    print(
        f"Chunking done: {len(chunks)} text chunk(s) created "  # 最终分块总数
        f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"
    )
    return chunks


# ---------------------------------------------------------------------------
# 5. 本地 BGE 向量化并保存到 FAISS
# ---------------------------------------------------------------------------

def build_embeddings() -> HuggingFaceBgeEmbeddings:
    """
    加载本地 BGE 嵌入模型（与 rag_engine 必须完全一致，否则检索向量空间对不上）。
    normalize_embeddings=True：向量做 L2 归一化，便于用内积近似余弦相似度。
    """
    return HuggingFaceBgeEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
        # 英文 BGE 检索时，query 侧建议加官方 instruction（文档侧一般不加）
        query_instruction=(
            "Represent this sentence for searching relevant passages: "
        ),
    )


def build_and_save_vectorstore(chunks: list[Document]) -> None:
    """
    用本地 BGE 生成向量，写入 FAISS，并保存到 config 指定路径。
    文件夹不存在时自动创建。
    """
    if not chunks:
        raise ValueError("No text chunks available to write into the vector store.")  # 没有文本块可写入

    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)

    print(f"\nStarting local embedding (model: {EMBEDDING_MODEL}, device: {EMBEDDING_DEVICE})...")  # 开始本地向量化
    print("First run may download the model from Hugging Face; please wait...")  # 首次运行会下载模型
    embeddings = build_embeddings()

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(VECTOR_STORE_PATH))

    print(f"Vector store saved to: {VECTOR_STORE_PATH}")  # 向量库已保存
    print(f"Indexed text chunks: {len(chunks)}")  # 入库文本块数量


# ---------------------------------------------------------------------------
# 6. 主流程
# ---------------------------------------------------------------------------

def main() -> None:
    """
    一键执行完整数据处理流水线：
    发现 PDF → 按页读取并清洗 → 分块 → 本地 BGE 向量化 → 保存 FAISS。
    """
    print("=" * 60)
    print("UUM Campus Virtual Assistant · Data Processing Pipeline")  # UUM 校园虚拟助手 · 数据处理流水线
    print("=" * 60)

    documents = load_all_documents()
    chunks = split_documents(documents)
    build_and_save_vectorstore(chunks)

    print("\n" + "=" * 60)
    print(
        "All steps completed. You can now load this vector store in the QA module."  # 全部完成
    )
    print("=" * 60)


if __name__ == "__main__":
    main()
