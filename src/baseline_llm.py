# src/baseline_llm.py: Pure LLM baseline without any RAG / vector retrieval
import pandas as pd
from openai import OpenAI
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, CHAT_MODEL, TEMPERATURE

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL
)

def baseline_single_answer(query: str):
    """Pure LLM baseline: directly send query without local knowledge retrieval."""
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": "Answer the user's question concisely."},
            {"role": "user", "content": query}
        ]
    )
    return resp.choices[0].message.content.strip()


def load_inference_questions(csv_path="data/test_questions.csv"):
    """Only load question_id and question, ground‑truth is never passed to LLM."""
    df = pd.read_csv(csv_path, encoding="utf‑8‑sig")
    return df[["question_id", "question"]].to_dict("records")


def batch_test_baseline(output_file="baseline_output.csv"):
    test_list = load_inference_questions()
    result_list = []
    total = len(test_list)
    for idx, item in enumerate(test_list):
        qid = item["question_id"]
        q = item["question"]
        print(f"[Baseline Progress {idx+1}/{total}] question_id:{qid}")
        ans = baseline_single_answer(q)
        result_list.append({
            "question_id": qid,
            "question": q,
            "baseline_answer": ans
        })
    df_out = pd.DataFrame(result_list)
    df_out.to_csv(output_file, index=False, encoding="utf‑8‑sig")
    print(f"✅Baseline batch test completed, output file: {output_file}")


if __name__ == "__main__":
    batch_test_baseline()
