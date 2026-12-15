"""Tool 层预留。

后续建议优先包装两个小工具：
- rag_search(query, top_k): 只返回检索结果；
- rag_answer(question, top_k): 返回答案和来源。

工具保持薄封装，业务逻辑仍然放在 rag/service.py。
"""
