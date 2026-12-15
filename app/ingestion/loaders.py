"""书籍解析注册表；新增格式只需注册一个 Path -> Book 的函数。"""

from __future__ import annotations
from collections.abc import Callable
from pathlib import Path
from ..models import Book
from .epub_loader import parse_epub
from .txt_loader import parse_txt

BOOK_LOADERS: dict[str, Callable[[Path], Book]] = {".epub": parse_epub, ".txt": parse_txt}
LOADER_VERSION = "epub-txt-v1"


def resolve_book_files(path: Path | str) -> list[Path]:
    """把文件或目录解析为受支持的书籍文件列表；目录递归且不区分扩展名大小写。"""
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in BOOK_LOADERS:
            raise ValueError(f"不支持的书籍格式：{path.suffix}；支持 {', '.join(BOOK_LOADERS)}")
        return [path.resolve()]
    if path.is_dir():
        return sorted(
            (
                item.resolve()
                for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in BOOK_LOADERS
            )
        )
    raise FileNotFoundError(f"路径不存在：{path}")


def load_book(path: Path | str) -> Book:
    """解析单个 EPUB/TXT 文件并返回统一的 Book 模型。"""
    files = resolve_book_files(path)
    if len(files) != 1 or not Path(path).is_file():
        raise ValueError("load_book 需要一个书籍文件路径。")
    return BOOK_LOADERS[files[0].suffix.lower()](files[0])
