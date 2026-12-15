# Tool 层扩展说明

Tool 的职责是参数校验、结果格式化和错误转换，不重复实现 RAG 逻辑。

建议接口：

    def rag_search(query: str, top_k: int = 4) -> list[dict]: ...
    def rag_answer(question: str, top_k: int = 4) -> dict: ...

这样无论后面接单 Agent、多 Agent 还是 MCP，都可以复用同一套工具。
