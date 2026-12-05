"""
RAG QA Engine: Accept user question → retrieve official document chunks from local FAISS →
call DeepSeek deepseek‑chat to generate answer strictly based on retrieved context (hallucination suppression).

Note: Must use identical BGE embedding model for building vector store and loading vector store, otherwise vector mismatch occurs.

Typical usage:
    from rag_engine import get_rag_answer
    answer, sources = get_rag_answer("How do I register for courses?")
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain_community.chat_models import ChatOpenAI
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS

from config import (
    CHAT_MODEL,
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DISCLAIMER,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL,
    RETRIEVAL_MAX_DISTANCE,
    TEMPERATURE,
    TOP_K,
    VECTOR_STORE_PATH,
)

# Fixed refusal reply when no valid document context found
NO_OFFICIAL_INFO_REPLY = (
    "No relevant official information is currently available. "
    "Please refer to the university's latest official notices, "
    "or contact the relevant administrative department."
)

# Module‑level cache
_vectorstore: FAISS | None = None
_llm: ChatOpenAI | None = None


# ---------------------------------------------------------------------------
# Query expansion: rephrase short / colloquial query for better English retrieval
# ---------------------------------------------------------------------------

_QUERY_EXPANSIONS = {
    "class drop": "course drop withdrawal discontinue subject registration cancel course",
    "drop class": "course drop withdrawal discontinue subject registration",
    "programme structure": "programme program structure academic handbook courses requirements curriculum",
    "program structure": "programme program structure academic handbook courses requirements curriculum",
    "what can i ask": "FAQ academic handbook login portal guidelines new students international mobility",
    "我可以问你什么": "FAQ academic handbook login portal guidelines new students what topics covered",
    "登录": "log in login UUM portal student app tutorial",
    "登入": "log in login UUM portal student app tutorial",
    "门户": "UUM portal student app login",
    "手册": "academic handbook programme structure",
}

_ZH_QUERY_MAP = {
    "登录": "How do new international students log in to the UUM portal and student app?",
    "登入": "How do new international students log in to the UUM portal and student app?",
    "门户": "How to log in to UUM portal student app tutorial",
    "手册": "Where can I find the academic handbook by school?",
    "实习": "What should students know about industrial training?",
    "注意事项": "Do's and don'ts for new international and mobility students",
    "常见问题": "FAQ general and academic for new students",
}


def contains_chinese(text: str) -> bool:
    """Detect whether input text contains Chinese characters."""
    return bool(re.search(r"[\u4e00‑\u9fff]", text or ""))


def translate_query_to_english(query: str) -> str:
    """
    Translate Chinese user query into concise English search query for embedding model.
    Use hard‑coded mapping first; fallback to LLM translation.
    """
    q = query.strip()
    if not contains_chinese(q):
        return q

    for key, english in _ZH_QUERY_MAP.items():
        if key in q:
            return english

    try:
        response = get_llm().invoke(
            "Translate the following campus‑related question into one concise English "
            "search query. Output English only, no quotes.\n\n"
            f"Question: {q}"
        )
        translated = (getattr(response, "content", None) or str(response)).strip()
        return translated or q
    except Exception:  # noqa: BLE001
        return f"{q} UUM portal login academic handbook student guideline"


def expand_query(query: str) -> str:
    """Light query expansion to improve vector search recall."""
    q = translate_query_to_english(query.strip())
    lower = q.lower()
    for key, expansion in _QUERY_EXPANSIONS.items():
        if key in lower or key in query:
            return f"{q} {expansion}"
    if len(q.split()) <= 3:
        return f"{q} UUM official student policy guideline"
    return q


# ---------------------------------------------------------------------------
# Vector store & LLM loader
# ---------------------------------------------------------------------------

def build_embeddings() -> HuggingFaceBgeEmbeddings:
    """BGE embedding configuration, keep consistent with data_process.py."""
    return HuggingFaceBgeEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
        query_instruction=(
            "Represent this sentence for searching relevant passages: "
        ),
    )


def get_vectorstore() -> FAISS:
    """Lazy‑load FAISS vector database."""
    global _vectorstore
    if _vectorstore is None:
        if not VECTOR_STORE_PATH.exists():
            raise FileNotFoundError(
                f"Vector store not found: {VECTOR_STORE_PATH}. Please run data_process.py first to build vector store."
            )
        _vectorstore = FAISS.load_local(
            str(VECTOR_STORE_PATH),
            build_embeddings(),
            allow_dangerous_deserialization=True,
        )
    return _vectorstore


def get_llm() -> ChatOpenAI:
    """Lazy‑load DeepSeek LLM instance."""
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            model_name=CHAT_MODEL,
            temperature=TEMPERATURE,
            openai_api_key=DEEPSEEK_API_KEY,
            openai_api_base=DEEPSEEK_BASE_URL,
        )
    return _llm


def build_rag_prompt() -> PromptTemplate:
    """Anti‑hallucination prompt template."""
    template = """You are the UUM Campus Virtual Assistant.
Answer ONLY using the official document excerpts in the context below.
Do NOT use outside knowledge. Do NOT invent policies, fees, dates, contacts, or links.

Decision rules:
1) If one or more excerpts clearly help answer the user question, write a concise English answer.
2) If the excerpts do not contain the full detail but tell WHERE to find it (for example an academic handbook link or contact), answer with that pointer and citation.
3) Use bullet points for steps when helpful.
4) Cite evidence as [source: filename, page: N] based on the metadata lines.
5) Only if the excerpts are unrelated or give no usable pointer, reply with EXACTLY this sentence:
{no_info_reply}

Official context:
{context}

User question: {question}

Answer:"""
    return PromptTemplate(
        input_variables=["context", "question"],
        partial_variables={"no_info_reply": NO_OFFICIAL_INFO_REPLY},
        template=template,
    )


# ---------------------------------------------------------------------------
# Retrieval and generation pipeline
# ---------------------------------------------------------------------------

def retrieve_relevant_docs(query: str) -> list[tuple[Document, float]]:
    """Perform similarity search and filter results by distance threshold."""
    store = get_vectorstore()
    search_query = expand_query(query)
    results = store.similarity_search_with_score(search_query, k=TOP_K)
    filtered = [
        (doc, float(score))
        for doc, score in results
        if float(score) <= RETRIEVAL_MAX_DISTANCE
    ]
    return filtered


def format_context(docs_with_scores: list[tuple[Document, float]]) -> str:
    """Format retrieved documents into context string with source metadata."""
    blocks: list[str] = []
    for i, (doc, score) in enumerate(docs_with_scores, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "N/A")
        content = (doc.page_content or "").strip()
        blocks.append(
            f"[Excerpt {i} | source: {source} | page: {page} | distance: {score:.3f}]\n"
            f"{content}"
        )
    return "\n\n".join(blocks)


def _format_sources(docs_with_scores: list[tuple[Document, float]]) -> list[dict[str, Any]]:
    """Format source metadata for frontend display."""
    formatted: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for doc, score in docs_with_scores:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "N/A")
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)
        snippet = (doc.page_content or "").strip()
        preview = snippet[:220] + ("..." if len(snippet) > 220 else "")
        formatted.append(
            {
                "source": source,
                "page": page,
                "score": round(float(score), 3),
                "preview": preview,
            }
        )
    return formatted


def _is_refusal(answer: str) -> bool:
    """Check whether LLM output matches pre‑defined refusal reply."""
    text = (answer or "").strip()
    return (
        text.startswith(NO_OFFICIAL_INFO_REPLY[:40])
        or "No relevant official information" in text
    )


def _sources_cited_in_answer(
    answer: str,
    docs_with_scores: list[tuple[Document, float]],
) -> list[tuple[Document, float]]:
    """Filter only sources actually cited in LLM answer, fallback to top‑2 chunks."""
    cited: list[tuple[Document, float]] = []
    lower_answer = (answer or "").lower()
    for doc, score in docs_with_scores:
        source = str(doc.metadata.get("source", "")).lower()
        page = str(doc.metadata.get("page", ""))
        if source and source in lower_answer:
            cited.append((doc, score))
            continue
        if source and f"page: {page}" in lower_answer and source.split(".")[0] in lower_answer:
            cited.append((doc, score))

    if cited:
        return cited
    return docs_with_scores[:2]


def get_rag_answer(query: str) -> tuple[str, list[dict[str, Any]]]:
    """
    Main RAG entry function.
    Returns (final_answer_text, list_of_source_metadata_dict).
    """
    if not query or not str(query).strip():
        return (f"Please enter a question.\n\n{DISCLAIMER}", [])

    try:
        docs_with_scores = retrieve_relevant_docs(query.strip())

        if not docs_with_scores:
            return (f"{NO_OFFICIAL_INFO_REPLY}\n\n{DISCLAIMER}", [])

        context = format_context(docs_with_scores)
        prompt = build_rag_prompt().format(
            context=context,
            question=query.strip(),
        )
        response = get_llm().invoke(prompt)
        raw_answer = (getattr(response, "content", None) or str(response)).strip()
        if not raw_answer:
            raw_answer = NO_OFFICIAL_INFO_REPLY

        if _is_refusal(raw_answer):
            sources: list[dict[str, Any]] = []
        else:
            used_docs = _sources_cited_in_answer(raw_answer, docs_with_scores)
            sources = _format_sources(used_docs)

        if DISCLAIMER not in raw_answer:
            answer = f"{raw_answer}\n\n{DISCLAIMER}"
        else:
            answer = raw_answer
        return answer, sources

    except FileNotFoundError as exc:
        return (f"Knowledge base is not ready yet: {exc}\n\n{DISCLAIMER}", [])
    except Exception as exc:  # noqa: BLE001
        return (
            "Sorry, something went wrong while generating the answer. Please try again later. "
            f"(Developer info: {type(exc).__name__})\n\n{DISCLAIMER}",
            [],
        )


def main() -> None:
    """Interactive command‑line test mode."""
    print("UUM Campus Virtual Assistant · RAG Engine")
    print("Type your question (or 'quit' to exit).")
    while True:
        query = input("\nQuestion: ").strip()
        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            break
        answer, sources = get_rag_answer(query)
        print("\nAnswer:\n", answer)
        print("\nSources:")
        if not sources:
            print("  (none)")
        else:
            for i, item in enumerate(sources, start=1):
                print(f"  [{i}] {item['source']} | page {item['page']} | dist {item['score']}")


if __name__ == "__main__":
    main()

# ===================== Batch test functions (append only) =====================
import pandas as pd

def load_inference_questions(csv_path="data/test_questions.csv"):
    """Load test questions, only question_id and question. Ground‑truth will NOT feed to LLM."""
    df = pd.read_csv(csv_path, encoding="utf‑8‑sig")
    return df[["question_id", "question"]].to_dict("records")


def batch_test_rag(output_file="rag_output.csv"):
    test_list = load_inference_questions()
    result_list = []
    total = len(test_list)
    for idx, item in enumerate(test_list):
        qid = item["question_id"]
        q = item["question"]
        print(f"[RAG Progress {idx+1}/{total}] question_id:{qid}")
        ans, sources_list = get_rag_answer(q)
        chunk_count = len(sources_list)
        result_list.append({
            "question_id": qid,
            "question": q,
            "rag_answer": ans,
            "retrieved_chunk_count": chunk_count
        })
    df_out = pd.DataFrame(result_list)
    df_out.to_csv(output_file, index=False, encoding="utf‑8‑sig")
    print(f"✅RAG batch test completed, output file: {output_file}")
