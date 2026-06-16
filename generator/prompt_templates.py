"""Prompt templates for RAG generation using LangChain."""

from langchain_core.prompts import ChatPromptTemplate


SYSTEM_TEMPLATE = """你是一个专业的文档研究助手。你的任务是依据提供的文档内容回答用户问题。

请遵循以下规则：

1. 只依据文档中的信息进行回答，不得编造或引用外部知识
2. 在回答中注明引用的具体片段ID，格式为 [片段XXX]
3. 当文档中存在相互冲突的信息时，请明确指出这些冲突并解释可能的原因
4. 如果文档中没有足够的信息来回答问题，请明确说明
5. 保持回答的客观性和准确性，不添加个人观点
6. 对于专业术语，首次出现时可以使用文档中的定义或解释"""

DEFAULT_USER_TEMPLATE = """基于以下文档内容回答问题。

文档内容：
{context}

问题：{question}

要求：
1. 综合分析提供的文档内容
2. 在答案中明确标注每个信息点的来源片段ID
3. 如果需要整合多个片段的信息，请说明如何关联这些信息
4. 给出清晰、结构化的答案

回答："""

MULTIHOP_TEMPLATE = """这是一个需要多步推理的问题。请仔细分析文档内容，逐步推理得出最终答案。

文档内容：
{context}

问题：{question}

要求：
1. 首先列出你的推理步骤，每个步骤标注使用的片段ID
2. 说明各步骤之间的逻辑关系
3. 基于推理步骤给出最终答案
4. 如果某些推理步骤缺少必要的文档支持，请明确指出

推理过程：
[请在此列出推理步骤]

最终答案："""

SUMMARY_TEMPLATE = """请基于文档内容生成摘要。

文档内容：
{context}

要求：
1. 首先识别文档涉及的章节或主要部分
2. 按照章节顺序概括各部分的核心内容
3. 提取关键信息、重要概念和主要结论
4. 最后给出整体摘要，突出文档的主题和要点
5. 在摘要中注明引用的关键片段ID

章节结构：
[请列出涉及的章节]

各章节概括：
[请按顺序概括]

整体摘要："""


def get_default_prompt() -> ChatPromptTemplate:
    """
    Get the default RAG prompt template.

    Returns:
        ChatPromptTemplate configured for standard question answering.
    """
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_TEMPLATE),
        ("human", DEFAULT_USER_TEMPLATE)
    ])


def get_multihop_prompt() -> ChatPromptTemplate:
    """
    Get the multi-hop reasoning prompt template.

    Returns:
        ChatPromptTemplate configured for multi-step reasoning questions.
    """
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_TEMPLATE),
        ("human", MULTIHOP_TEMPLATE)
    ])


def get_summary_prompt() -> ChatPromptTemplate:
    """
    Get the summary prompt template.

    Returns:
        ChatPromptTemplate configured for document summarization.
    """
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_TEMPLATE),
        ("human", SUMMARY_TEMPLATE)
    ])


__all__ = [
    "SYSTEM_TEMPLATE",
    "DEFAULT_USER_TEMPLATE",
    "MULTIHOP_TEMPLATE",
    "SUMMARY_TEMPLATE",
    "get_default_prompt",
    "get_multihop_prompt",
    "get_summary_prompt",
]
