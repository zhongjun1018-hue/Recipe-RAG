# run_evaluation.py
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
    answer_correctness,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

sys.path.append(str(Path(__file__).parent.parent))
from main import RecipeRAGSystem
from evaluation.evaluation_dataset import EVAL_DATASET

load_dotenv()

# 1. 初始化 RAG 系统
rag = RecipeRAGSystem()
rag.initialize_system()
rag.build_knowledge_base()

# 2. 跑测评集，通过 ask_question 走完整 Self-RAG 管线
records = {
    "question":      [],
    "contexts":      [],   # List[List[str]]: 每个样本对应 N 个 context 字符串
    "answer":        [],
    "ground_truth":  [],
}

for i, item in enumerate(EVAL_DATASET):
    q = item["question"]
    print(f"\n{'='*60}")
    print(f"评测样本 {i+1}/{len(EVAL_DATASET)}: {q}")
    print(f"{'='*60}")

    # 直接调用 ask_question，走完整 Self-RAG 流程
    # stream=False 以触发支撑性检查
    result = rag.ask_question(q, stream=False)

    records["question"].append(q)
    records["contexts"].append(result["contexts"] if result["contexts"] else [""])
    records["answer"].append(result["answer"])
    records["ground_truth"].append(item["ground_truth"])

dataset = Dataset.from_dict(records)


# 3. 配置评估用的 LLM 和 Embedding
deepseek_llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
    temperature=0.0,
    max_tokens=2048,
)
judge_llm = LangchainLLMWrapper(deepseek_llm)

bge_emb = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
judge_emb = LangchainEmbeddingsWrapper(bge_emb)

# 4. 评估
metrics = [
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
    answer_correctness,
]
result = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=judge_llm,
    embeddings=judge_emb,
)

# 5. 输出
print(result)
df = result.to_pandas()
df.to_csv(Path(__file__).parent / "results" / "ragas_eval_result.csv", index=False)

# 找出最差的几条 case 重点排查
question_col = "user_input" if "user_input" in df.columns else "question"
answer_col = "response" if "response" in df.columns else "answer"

print("\n=== Faithfulness 最差的 5 条 ===")
print(df.nsmallest(5, "faithfulness")[[question_col, "faithfulness", answer_col]])
