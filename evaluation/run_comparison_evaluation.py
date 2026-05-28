"""
Self-RAG vs. Skill-Based 对比评估脚本

使用 RAGAS 指标对比两种方案的检索和生成质量：
  Pass 1: Self-RAG (FAISS + BM25 混合检索 + 多路由生成)
  Pass 2: Skill-Based (关键词文件搜索 + 单一 LLM 生成)

输出:
  comparison_self_rag.csv      — Self-RAG 逐题结果
  comparison_skill.csv         — Skill 逐题结果
  comparison_per_question.csv  — 逐题 5 指标对比 + delta
"""

import os
import sys
import re
import logging
from pathlib import Path
from dataclasses import dataclass, field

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
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

sys.path.append(str(Path(__file__).parent.parent))
from main import RecipeRAGSystem
from evaluation.evaluation_dataset import EVAL_DATASET

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ==========================================================================
# 常量
# ==========================================================================
METRIC_NAMES = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "answer_correctness",
    "context_recall",
]

# 分类同义词 → 目录名
CATEGORY_TO_DIR = {
    "荤菜": "meat_dish", "肉菜": "meat_dish", "肉类菜": "meat_dish",
    "素菜": "vegetable_dish", "蔬菜": "vegetable_dish", "青菜": "vegetable_dish",
    "汤品": "soup", "汤类": "soup", "汤": "soup",
    "甜品": "dessert", "甜点": "dessert", "点心": "dessert", "甜食": "dessert",
    "早餐": "breakfast", "早饭": "breakfast", "早点": "breakfast",
    "主食": "staple", "面食": "staple",
    "水产": "aquatic", "海鲜": "aquatic",
    "调料": "condiment", "酱料": "condiment", "调味料": "condiment",
    "饮品": "drink", "饮料": "drink", "茶饮": "drink",
    "半成品": "semi-finished",
}

# 星级模式 → 难度标签（按长度降序，避免 ★ 抢在 ★★★★ 前面）
STAR_PATTERNS = [
    ("★★★★★", "非常困难"), ("五星", "非常困难"), ("5星", "非常困难"),
    ("★★★★", "困难"), ("四星", "困难"), ("4星", "困难"),
    ("★★★", "中等"), ("三星", "中等"), ("3星", "中等"),
    ("★★", "简单"), ("二星", "简单"), ("2星", "简单"), ("两星", "简单"),
    ("★", "非常简单"), ("一星", "非常简单"), ("1星", "非常简单"),
]

DIFFICULTY_TEXT = {
    "简单": "简单", "入门": "简单", "新手": "简单", "基础": "简单",
    "中等": "中等", "进阶": "中等",
    "困难": "困难", "高级": "困难", "复杂": "困难",
    "非常困难": "非常困难", "大师": "非常困难",
}

# 判断是否为 list 类型问题
LIST_PATTERN = re.compile(r"(有哪|推荐|介绍|列出|列举|有哪些|有什么)")


# ==========================================================================
# SkillBasedRetriever
# ==========================================================================
@dataclass
class FileEntry:
    filepath: str
    dish_name: str
    category_dir: str
    content: str


class SkillBasedRetriever:
    """纯关键词搜索，模拟 Claude skill 的检索行为。"""

    DISHES_DIR = Path(__file__).parent.parent / "data" / "dishes"

    def __init__(self):
        self.file_index: list[FileEntry] = self._build_file_index()

    # ------------------------------------------------------------------
    # 构建文件索引
    # ------------------------------------------------------------------
    def _build_file_index(self) -> list[FileEntry]:
        dishes_dir = self.DISHES_DIR.resolve()
        entries = []
        for md_file in dishes_dir.rglob("*.md"):
            # 排除模板目录
            if "template" in md_file.parts:
                continue
            try:
                content = md_file.read_text(encoding="utf-8")
            except Exception:
                continue

            # 找到分类目录名（dishes/ 下的第一级子目录）
            try:
                rel = md_file.relative_to(dishes_dir)
                category_dir = rel.parts[0]  # e.g. meat_dish, soup
            except ValueError:
                category_dir = ""

            dish_name = md_file.stem
            entries.append(FileEntry(
                filepath=str(md_file),
                dish_name=dish_name,
                category_dir=category_dir,
                content=content,
            ))
        logger.info(f"SkillBasedRetriever 索引构建完成: {len(entries)} 个食谱文件")
        return entries

    # ------------------------------------------------------------------
    # 关键词提取
    # ------------------------------------------------------------------
    def _extract_keywords(self, question: str) -> dict:
        """从问题中提取分类、难度、菜品名、其他关键词。"""
        kw: dict = {"category_dir": None, "difficulty": None,
                     "dish_name": None, "extra_keywords": []}

        # 1) 分类
        # 按同义词长度降序匹配，避免短词抢先
        for syn in sorted(CATEGORY_TO_DIR, key=len, reverse=True):
            if syn in question:
                kw["category_dir"] = CATEGORY_TO_DIR[syn]
                break

        # 2) 难度（星级模式）
        for pattern, label in STAR_PATTERNS:
            if pattern in question:
                kw["difficulty"] = label
                break
        # 文字难度
        if kw["difficulty"] is None:
            for text, label in DIFFICULTY_TEXT.items():
                if text in question:
                    kw["difficulty"] = label
                    break

        # 3) 菜品名（遍历所有已知菜名，找最长匹配）
        best_name = ""
        for entry in self.file_index:
            name = entry.dish_name
            if name in question and len(name) > len(best_name):
                best_name = name
        kw["dish_name"] = best_name if best_name else None

        # 4) 提取额外关键词：去掉已匹配的分类/菜名后，切出 2-3 字中文词
        q = question
        if kw["dish_name"]:
            q = q.replace(kw["dish_name"], "")
        if kw["category_dir"]:
            for syn in CATEGORY_TO_DIR:
                if CATEGORY_TO_DIR[syn] == kw["category_dir"] and syn in q:
                    q = q.replace(syn, "")

        # 先尝试用问题中的片段匹配文件名（用于"红烧肉"→"红烧*"类场景）
        fname_candidates = []
        if not kw["dish_name"]:
            seen = set()
            for entry in self.file_index:
                name = entry.dish_name
                # 文件名中的每个 2+ 字片段
                for length in range(min(len(name), 4), 1, -1):
                    for start in range(len(name) - length + 1):
                        frag = name[start:start + length]
                        if len(frag) >= 2 and frag in question and frag not in seen:
                            fname_candidates.append(frag)
                            seen.add(frag)
            # 按长度降序，取最长的几个
            fname_candidates.sort(key=len, reverse=True)
            kw["fname_fragments"] = fname_candidates[:5]
        else:
            kw["fname_fragments"] = []

        # 简单中文分词：提取 2-3 字连续中文片段
        stopwords = {
            "怎么", "做法", "需要", "哪些", "什么", "多少",
            "有哪", "有哪些", "推荐", "介绍", "列出", "列举", "如何",
            "可以", "适合", "相关", "就是", "是否", "为啥",
            "因为", "还是", "大约", "关于", "非常", "就是",
            "时候", "为什么", "有什么", "可以吗",
            "菜品", "食物", "烹饪", "厨师",
        }
        keywords = []
        for m in re.finditer(r"[\u4e00-\u9fff]{2,3}", q):
            word = m.group()
            if word not in stopwords:
                keywords.append(word)
        kw["extra_keywords"] = keywords

        return kw

    # ------------------------------------------------------------------
    # 文件评分
    # ------------------------------------------------------------------
    def _score_file(self, entry: FileEntry, kw: dict) -> float:
        score = 0.0
        content = entry.content
        fname = entry.dish_name

        # 菜名精确匹配文件名
        if kw["dish_name"] and kw["dish_name"] == fname:
            score += 100
        # 菜名出现在内容中
        elif kw["dish_name"] and kw["dish_name"] in content:
            score += 80

        # 文件名片段匹配（用于"红烧肉"→"红烧*"类场景）
        for frag in kw.get("fname_fragments", []):
            if frag in fname:
                score += 40
                break  # 只算一次

        # 分类目录匹配
        if kw["category_dir"] and kw["category_dir"] == entry.category_dir:
            score += 50

        # 难度匹配（仅用星号模式，避免文字"困难"误匹配）
        if kw["difficulty"]:
            diff_star = {
                "非常简单": ["★\n"],
                "简单": ["★★\n"],
                "中等": ["★★★\n"],
                "困难": ["★★★★\n"],
                "非常困难": ["★★★★★\n"],
            }
            patterns = diff_star.get(kw["difficulty"], [])
            if any(p in content for p in patterns):
                score += 30

        # 额外关键词
        for w in kw["extra_keywords"]:
            if w in fname:
                score += 15
            elif w in content:
                score += 10

        return score

    # ------------------------------------------------------------------
    # 搜索入口
    # ------------------------------------------------------------------
    def search(self, question: str, max_results: int = None) -> list[str]:
        """返回按相关性排序的食谱文件内容列表。"""
        is_list = bool(LIST_PATTERN.search(question))
        if max_results is None:
            max_results = 20 if is_list else 5

        kw = self._extract_keywords(question)
        scored = []
        for entry in self.file_index:
            s = self._score_file(entry, kw)
            if s > 0:
                scored.append((s, entry))
        scored.sort(key=lambda x: x[0], reverse=True)

        results = [entry.content for _, entry in scored[:max_results]]
        logger.info(f"Skill search '{question[:30]}...' → {len(results)} 个结果 (kw={kw})")
        return results


# ==========================================================================
# Skill 回答生成
# ==========================================================================
SKILL_PROMPT = ChatPromptTemplate.from_template("""你是一位专业的烹饪助手。请根据提供的食谱文件内容回答用户的问题。

【回答要求】
1. 仅根据提供的食谱文件内容回答，不要编造食谱中未提及的信息
2. 食谱中的 ★ 符号代表难度（★越多越难）
3. 具体数字（用量、温度、时间）必须与食谱原文一致
4. 如果提供的食谱不足以回答问题，明确说明
5. 如果没有提供任何食谱，请告知用户知识库中没有相关信息

用户问题: {question}

食谱文件内容:
{context}

回答:""")


def generate_skill_answer(llm, question: str, context_text: str) -> str:
    """用单一 prompt 生成回答。"""
    chain = SKILL_PROMPT | llm | StrOutputParser()
    return chain.invoke({"question": question, "context": context_text})


# ==========================================================================
# 评估主流程
# ==========================================================================
def run_self_rag_pass(rag: RecipeRAGSystem) -> dict:
    """Pass 1: Self-RAG 管线。"""
    records = {"question": [], "contexts": [], "answer": [], "ground_truth": []}

    for i, item in enumerate(EVAL_DATASET):
        q = item["question"]
        print(f"\n{'='*60}")
        print(f"[Self-RAG] 评测样本 {i+1}/{len(EVAL_DATASET)}: {q}")
        print(f"{'='*60}")

        result = rag.ask_question(q, stream=False)

        records["question"].append(q)
        records["contexts"].append(result["contexts"] if result["contexts"] else [""])
        records["answer"].append(result["answer"])
        records["ground_truth"].append(item["ground_truth"])

    return records


def run_skill_pass(llm, retriever: SkillBasedRetriever) -> dict:
    """Pass 2: Skill-based 关键词搜索 + LLM 生成。"""
    records = {"question": [], "contexts": [], "answer": [], "ground_truth": []}

    for i, item in enumerate(EVAL_DATASET):
        q = item["question"]
        print(f"\n{'='*60}")
        print(f"[Skill] 评测样本 {i+1}/{len(EVAL_DATASET)}: {q}")
        print(f"{'='*60}")

        matched_contents = retriever.search(q)
        contexts = matched_contents if matched_contents else [""]

        context_text = "\n\n---\n\n".join(
            f"[食谱{j+1}]\n{c}" for j, c in enumerate(matched_contents)
        ) if matched_contents else "（未找到相关食谱文件）"

        answer = generate_skill_answer(llm, q, context_text)
        print(f"回答预览: {answer[:100]}...")

        records["question"].append(q)
        records["contexts"].append(contexts)
        records["answer"].append(answer)
        records["ground_truth"].append(item["ground_truth"])

    return records


def run_ragas_eval(records: dict, judge_llm, judge_emb, label: str) -> Dataset:
    """对一组 records 运行 RAGAS 评估。"""
    print(f"\n{'='*60}")
    print(f"正在评估 {label} ...")
    print(f"{'='*60}")

    dataset = Dataset.from_dict(records)
    metrics = [context_precision, context_recall, faithfulness,
               answer_relevancy, answer_correctness]

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_emb,
    )
    return result


# ==========================================================================
# 对比输出
# ==========================================================================
def _metric_avg(result_df, metric: str) -> float:
    """从 RAGAS DataFrame 中计算某个指标的平均值。"""
    import pandas as pd
    col_vals = result_df[metric].dropna()
    if len(col_vals) == 0:
        return float("nan")
    return float(col_vals.mean())


def print_comparison(sr_df, sk_df):
    """打印汇总对比表。"""
    print(f"\n{'='*70}")
    print(f"{'Metric':<25} {'Self-RAG':>10} {'Skill-Based':>12} {'Delta':>10} {'Winner':>10}")
    print("-" * 70)

    for m in METRIC_NAMES:
        sr = _metric_avg(sr_df, m)
        sk = _metric_avg(sk_df, m)
        delta = sk - sr
        if delta > 0.01:
            winner = "Skill"
        elif delta < -0.01:
            winner = "Self-RAG"
        else:
            winner = "Tie"
        print(f"{m:<25} {sr:>10.4f} {sk:>12.4f} {delta:>+10.4f} {winner:>10}")

    print("=" * 70)


def save_per_question_comparison(sr_df, sk_df, output_path: str):
    """逐题对比，输出 CSV。"""
    rows = []
    for i in range(len(sr_df)):
        row = {"question": sr_df.iloc[i].get("user_input", sr_df.iloc[i].get("question", ""))}
        for m in METRIC_NAMES:
            sr_val = sr_df.iloc[i].get(m, None)
            sk_val = sk_df.iloc[i].get(m, None)
            row[f"self_rag_{m}"] = sr_val
            row[f"skill_{m}"] = sk_val
            if sr_val is not None and sk_val is not None:
                row[f"delta_{m}"] = sk_val - sr_val
            else:
                row[f"delta_{m}"] = None
        rows.append(row)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n逐题对比已保存到: {output_path}")

    # 打印最显著的差异
    print("\n=== Skill 显著优于 Self-RAG 的题目 (delta > 0.3) ===")
    for m in METRIC_NAMES:
        col = f"delta_{m}"
        wins = df[df[col] > 0.3].sort_values(col, ascending=False)
        for _, r in wins.head(3).iterrows():
            print(f"  [{m}] {r['question'][:40]}... delta={r[col]:+.4f}")

    print("\n=== Self-RAG 显著优于 Skill 的题目 (delta < -0.3) ===")
    for m in METRIC_NAMES:
        col = f"delta_{m}"
        wins = df[df[col] < -0.3].sort_values(col)
        for _, r in wins.head(3).iterrows():
            print(f"  [{m}] {r['question'][:40]}... delta={r[col]:+.4f}")


# ==========================================================================
# main
# ==========================================================================
def main():
    print("=" * 60)
    print("Self-RAG vs. Skill-Based 对比评估")
    print("=" * 60)

    # ---- 初始化 Self-RAG 系统 ----
    print("\n[1/5] 初始化 Self-RAG 系统...")
    rag = RecipeRAGSystem()
    rag.initialize_system()
    rag.build_knowledge_base()

    # ---- 初始化 Skill 检索器 + LLM ----
    print("\n[2/5] 初始化 Skill-based 检索器...")
    retriever = SkillBasedRetriever()

    skill_llm = ChatOpenAI(
        model="deepseek-chat",
        temperature=0.1,
        max_tokens=2048,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
    )

    # ---- Pass 1: Self-RAG ----
    print("\n[3/5] Pass 1: Self-RAG 评测...")
    sr_records = run_self_rag_pass(rag)

    # ---- Pass 2: Skill-based ----
    print("\n[4/5] Pass 2: Skill-based 评测...")
    sk_records = run_skill_pass(skill_llm, retriever)

    # ---- 初始化 Judge LLM / Embedding ----
    judge_llm = LangchainLLMWrapper(ChatOpenAI(
        model="deepseek-chat",
        temperature=0.0,
        max_tokens=2048,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
    ))
    judge_emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    ))

    # ---- RAGAS 评估 ----
    print("\n[5/5] RAGAS 评估...")
    sr_result = run_ragas_eval(sr_records, judge_llm, judge_emb, "Self-RAG")
    sk_result = run_ragas_eval(sk_records, judge_llm, judge_emb, "Skill-Based")

    # ---- 输出 ----
    sr_df = sr_result.to_pandas()
    sk_df = sk_result.to_pandas()

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    print_comparison(sr_df, sk_df)

    sr_df.to_csv(results_dir / "comparison_self_rag.csv", index=False, encoding="utf-8-sig")
    sk_df.to_csv(results_dir / "comparison_skill.csv", index=False, encoding="utf-8-sig")

    save_per_question_comparison(sr_df, sk_df, str(results_dir / "comparison_per_question.csv"))

    print("\n评估完成！")


if __name__ == "__main__":
    main()
