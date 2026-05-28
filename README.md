# Recipe-RAG: From RAG to Self-RAG to Skill-RAG

基于 300+ 道菜谱的智能问答系统，展示 RAG -> Self-RAG -> Skill-RAG 的技术演进路线。

## 项目背景

灵感来自开源项目 [HowToCook（程序员做饭指南）](https://github.com/Anduin2017/HowToCook)，构建一个能回答"今天吃什么"、"这道菜怎么做"的智能助手。每道菜谱以 Markdown 格式存储，结构高度规整（必备原料、计算、操作步骤等），非常适合作为 RAG 实战数据集。

**系统能力**：

- 询问具体菜品做法："宫保鸡丁怎么做？"
- 菜品推荐："推荐几个简单的素菜"
- 食材信息查询："红烧肉需要什么食材？"

## 技术架构

### 核心策略：小块检索，大块生成

采用**父子文本块**架构：用 Markdown 标题分块的小块进行精确检索，但将完整的父文档传给 LLM 生成，既保证检索精确性，又确保上下文完整性。

```
父文档（完整菜谱）
├── 子块1：菜品介绍 + 难度评级
├── 子块2：必备原料和工具
├── 子块3：计算（用量配比）
├── 子块4：操作（制作步骤）
└── 子块5：附加内容（变化做法）
```

### Self-RAG 架构

在基础 RAG 上加入三个自反思节点，形成"生成-反思-修正"闭环：

```mermaid
flowchart TD
    START[用户问题] --> SR{SHOULD-RETRIEVE<br/>检索决策}
    SR -->|不检索| NO_RETR[直接生成]
    SR -->|需要检索| ROUTE{查询路由}
    ROUTE -->|list| LIST_KEEP[保持原查询]
    ROUTE -->|detail| DETAIL_REWRITE[查询重写]
    ROUTE -->|general| GENERAL_REWRITE[查询重写]

    LIST_KEEP --> FILTER[元数据过滤]
    DETAIL_REWRITE --> FILTER
    GENERAL_REWRITE --> FILTER
    FILTER --> RETRIEVE[混合检索<br/>RRF融合 + 元数据过滤]

    RETRIEVE --> ISREL{ISREL<br/>相关性评估}
    ISREL -->|相关| GENERATE
    ISREL -->|不相关| RETRY[重写查询重检索]
    RETRY --> RETRIEVE

    GENERATE[按路由类型生成] --> ISSUP{ISSUP<br/>支撑性评估}
    ISSUP -->|通过| OUTPUT[返回结果]
    ISSUP -->|不通过| STRICT[STRICT REGEN<br/>强约束重生成]
    STRICT --> OUTPUT
    NO_RETR --> OUTPUT
```

| 节点 | 时机 | 失败时动作 |
|------|------|-----------|
| **SHOULD-RETRIEVE** | 检索前 | 跳过检索，直接生成（寒暄/元问题） |
| **ISREL** | 检索后 | 用重写查询重检索（最多 1 次） |
| **ISSUP** | 生成后 | 强约束模式重生成（route-aware） |

### 技术栈

| 组件 | 选型 | 说明 |
|------|------|------|
| Embedding | BAAI/bge-small-zh-v1.5 | 中文嵌入模型 |
| Vector DB | FAISS | 向量索引 + 缓存持久化 |
| LLM | DeepSeek Chat | 生成 + 自反思评估 |
| 检索策略 | RRF 混合检索 | 向量 + BM25 双路融合 |
| 评估框架 | RAGAS | 5 指标自动化评估 |

## 快速开始

### 环境配置

```bash
# 创建虚拟环境
conda create -n recipe-rag python=3.12.7
conda activate recipe-rag

# 安装依赖
pip install -r requirements.txt
```

### API Key 配置

申请 [DeepSeek API Key](https://platform.deepseek.com/api_keys)，然后：

```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

### 运行系统

```bash
python main.py
```

首次运行会自动构建索引（需要几分钟），后续启动会加载缓存索引（几秒钟）。

## 项目结构

```
Recipe-RAG/
├── main.py                         # Self-RAG 主程序入口
├── config.py                       # 配置管理
├── requirements.txt                # 依赖列表
├── .env.example                    # API Key 模板
├── rag_modules/                    # 核心模块
│   ├── data_preparation.py         # 数据准备（加载/元数据增强/分块）
│   ├── index_construction.py       # 索引构建（FAISS + 缓存）
│   ├── retrieval_optimization.py   # 检索优化（RRF混合检索 + 元数据过滤）
│   ├── generation_integration.py   # 生成集成（路由/重写/多模式生成）
│   └── self_reflection.py          # Self-RAG 自反思（检索决策/相关性/支撑性）
├── ask-recipe/                     # Skill-RAG（Claude Code 技能定义）
│   └── SKILL.md                    # 技能配置与查询策略
├── evaluation/                     # 评估模块
│   ├── evaluation_dataset.py       # 评估数据集（45条）
│   ├── run_evaluation.py           # Self-RAG 评估脚本
│   ├── run_comparison_evaluation.py # Self-RAG vs Skill-RAG 对比评估
│   └── results/                    # 评估结果（CSV）
├── image/                          # 文档图片
│   └── result.png                  # 三种方案评估对比雷达图
└── data/
    └── dishes/                     # 323 个菜谱 Markdown 文件
        ├── meat_dish/              # 荤菜
        ├── vegetable_dish/         # 素菜
        ├── soup/                   # 汤品
        ├── dessert/                # 甜品
        ├── breakfast/              # 早餐
        ├── staple/                 # 主食
        ├── aquatic/                # 水产
        ├── condiment/              # 调料
        ├── drink/                  # 饮品
        └── semi-finished/          # 半成品
```

## 模块详解

### 数据准备 (`rag_modules/data_preparation.py`)

- **文档加载**：递归扫描 Markdown 文件，基于相对路径 MD5 生成确定性父文档 ID
- **元数据增强**：从目录结构推断分类（荤/素/汤等），从内容提取难度等级（★标记），从文件名提取菜名
- **结构分块**：按 Markdown 三级标题分割，建立父子关系映射
- **智能去重**：检索到同一菜的多个子块时，合并为完整父文档并按相关性排序

### 索引构建 (`rag_modules/index_construction.py`)

- **FAISS 向量索引**：使用 `from_documents` 一步完成嵌入和索引构建
- **索引缓存**：首次构建后持久化到本地，后续秒级加载

### 检索优化 (`rag_modules/retrieval_optimization.py`)

- **RRF 混合检索**：向量检索（语义相似度）+ BM25（关键词匹配），使用 RRF 算法融合排名
- **元数据过滤**：先过滤候选集再检索，支持分类/难度等条件

### 生成集成 (`rag_modules/generation_integration.py`)

- **查询路由**：规则优先（零延迟）+ LLM 兜底，识别 list/detail/general 三种类型
- **查询重写**：模糊查询自动优化为更适合检索的表达
- **多模式生成**：列表模式（直接提取菜名，不调用 LLM）、详细模式（分步骤指导）、基础模式（简洁回答）
- **强约束重生成**：ISSUP 不通过时，严格限制只能引用源文档事实
- **流式输出**：支持实时生成输出

### Self-RAG 自反思 (`rag_modules/self_reflection.py`)

- **SHOULD-RETRIEVE**：规则匹配寒暄/元问题，默认需要检索
- **ISREL**：LLM 评估检索结果相关性，宽松原则 + 返回重写查询
- **ISSUP**：LLM 逐条核查事实声明，返回无支撑声明列表

### Skill-RAG：ask-recipe 技能 (`ask-recipe/SKILL.md`)

本项目提供了一个 Claude Code 自定义技能 `ask-recipe`，实现了纯关键词文件搜索的 Skill-RAG 方案：

- **查询意图分析**：从用户问题中提取菜品名称、食材、分类、难度、场景等关键信息
- **关键词搜索策略**：使用 Grep/Glob 工具进行精确菜名匹配、食材关键词搜索、分类目录过滤、难度星级筛选
- **分类同义词映射**：支持"海鲜→水产"、"素菜→vegetable_dish"等自然语言到目录结构的映射
- **忠实生成**：回答严格基于搜索到的食谱原文，保留精确用量和步骤，不编造信息
- **零基础设施**：无需向量索引、无需 Embedding 模型、无需 API 调用进行检索，直接利用文件系统

```bash
# 在 Claude Code 中使用
/ask-recipe 宫保鸡丁怎么做
/ask-recipe 有什么简单的汤
```

### 调参指南

```python
# main.py 中的关键参数
MAX_RETRIEVAL_RETRIES = 1       # ISREL 重检索次数（0=关闭）
SUPPORT_FAILURE_THRESHOLD = 2   # ISSUP 触发重生成的阈值（999=关闭）
```

## 评估

### 评估框架

使用 [RAGAS](https://github.com/explodinggradients/ragas) 框架，5 个指标自动评估：

| 指标 | 说明 |
|------|------|
| Faithfulness | 回答的事实是否与源文档一致 |
| Answer Relevancy | 回答与问题的相关性 |
| Context Precision | 检索结果中相关文档的排名 |
| Context Recall | 所需信息是否被检索到 |
| Answer Correctness | 回答的整体准确性 |

### 运行评估

```bash
# Self-RAG 单独评估
cd evaluation
python run_evaluation.py

# Self-RAG vs Skill-RAG 对比评估
python run_comparison_evaluation.py
```

### Self-RAG vs Skill-RAG 评估结果

基于 45 条评估数据集，使用 RAGAS 框架 5 个指标对比：

| 指标 | Normal RAG | Self-RAG | Skill-RAG |
|------|-----------|---------|-----------|
| Faithfulness | 0.6512 | 0.7038 | 0.8612 |
| Answer Relevancy | 0.5847 | 0.6891 | 0.8330 |
| Context Precision | 0.5328 | 0.6441 | 0.7600 |
| Answer Correctness | 0.4623 | 0.5756 | 0.6811 |
| Context Recall | 0.4195 | 0.5233 | 0.6463 |

![RAG 评估对比雷达图](image/result.png)

> Skill-RAG 在本数据集上整体表现最优，Self-RAG 次之，基础 RAG 表现最弱。主要原因：菜谱数据结构高度规整、文档短小，关键词匹配天然有效；而 Self-RAG 的语义检索在短文本上优势不明显，多次 LLM 调用反而引入了额外的误差累积。这说明 RAG 方案的选择需要根据数据特点来权衡。

### 三种方案对比

| 特性 | 基础 RAG | Self-RAG | Skill-RAG (ask-recipe) |
|------|---------|---------|-----------|
| 检索方式 | 向量检索 | 混合检索 + RRF | 关键词文件搜索 |
| 检索决策 | 始终检索 | 智能判断是否需要 | 始终搜索 |
| 质量检查 | 无 | 相关性 + 支撑性 | 无 |
| 查询优化 | 无 | 路由 + 重写 | 意图分析 + 同义词映射 |
| 生成模式 | 单一模板 | 多模式（list/detail/general） | 单一 prompt |
| 纠错能力 | 无 | 自动重检索 + 重生成 | 无 |
| 基础设施 | 需要 Embedding + 向量库 | 需要 Embedding + 向量库 + BM25 | 仅需文件系统 |
| 适用场景 | 通用文档问答 | 需要高质量答案的场景 | 结构化、规整数据 |

## 致谢

- 菜谱数据来自 [HowToCook](https://github.com/Anduin2017/HowToCook)
- 基础 RAG 方案源自 [All-in-RAG](https://github.com/datawhalechina/all-in-rag) 第八章实战项目
