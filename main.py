"""本地启动入口。

直接在 IDE 中运行此文件，即可询问已入库的书或进入角色场景。
输入 /ingest 导入 EPUB/TXT，/help 查看操作，/exit 结束。
"""
from app.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
