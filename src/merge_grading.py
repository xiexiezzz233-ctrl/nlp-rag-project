import pandas as pd

def build_grading_sheet():
    df_full = pd.read_csv("data/test_questions.csv", encoding="utf‑8‑sig")
    df_rag = pd.read_csv("rag_output.csv", encoding="utf‑8‑sig")
    df_base = pd.read_csv("baseline_output.csv", encoding="utf‑8‑sig")

    df_merge = df_full.merge(
        df_rag[["question_id","rag_answer","retrieved_chunk_count"]],
        on="question_id", how="left"
    )
    df_merge = df_merge.merge(
        df_base[["question_id","baseline_answer"]],
        on="question_id", how="left"
    )
    # Manual human evaluation columns
    df_merge["fact_correct_rag"] = ""
    df_merge["hallucination_rag"] = ""
    df_merge["fact_correct_baseline"] = ""
    df_merge["hallucination_baseline"] = ""
    df_merge["note"] = ""

    df_merge.to_csv("grading_sheet.csv", index=False, encoding="utf‑8‑sig")
    print("✅Grading sheet generated: grading_sheet.csv")
    print("Hint: Manual fill value 1 / 0. fact_correct(1=correct), hallucination(1=has hallucination)")


if __name__ == "__main__":
    build_grading_sheet()
