import pandas as pd

def calc_metrics():
    df = pd.read_csv("grading_sheet.csv", encoding="utf‑8‑sig")
    df_valid = df.dropna(subset=["fact_correct_rag","hallucination_rag"])
    total = len(df_valid)

    if total <= 0:
        print("⚠️ Warning: No valid graded records. Please complete manual grading in grading_sheet.csv first.")
        return

    rag_acc = df_valid["fact_correct_rag"].sum() / total
    rag_hallu_rate = df_valid["hallucination_rag"].sum() / total
    base_acc = df_valid["fact_correct_baseline"].sum() / total
    base_hallu_rate = df_valid["hallucination_baseline"].sum() / total

    print("======== Experiment Metrics Results ========")
    print(f"Total valid graded questions: {total}")
    print(f"RAG factual accuracy: {rag_acc:.2%}")
    print(f"RAG hallucination rate: {rag_hallu_rate:.2%}")
    print(f"Baseline(plain LLM) factual accuracy: {base_acc:.2%}")
    print(f"Baseline(plain LLM) hallucination rate: {base_hallu_rate:.2%}")


if __name__ == "__main__":
    calc_metrics()
