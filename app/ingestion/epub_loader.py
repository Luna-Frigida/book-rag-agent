"""EPUB 解析。

只使用标准库：
1. 读取 META-INF/container.xml 找到 OPF；
2. 从 OPF 的 spine 按顺序读取 XHTML；
3. 提取正文与章节标题。

不依赖 ebooklib/bs4，避免为了一个 EPUB 引入较重的依赖。
"""

from __future__ import annotations
import hashlib
import posixpath
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET
from ..models import Book, Chapter


class EpubError(RuntimeError):
    """EPUB 文件格式或内容错误。"""


class _XhtmlTextExtractor(HTMLParser):
    """轻量 XHTML 文本提取器：跳过脚本样式、保留块级换行并收集前三级标题。"""

    _SKIP_TAGS = {"head", "script", "style", "svg", "math", "noscript"}
    _BLOCK_TAGS = {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "section",
        "article",
        "blockquote",
        "pre",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "table",
        "ul",
        "ol",
    }
    _HEADING_TAGS = {"h1", "h2", "h3"}

    def __init__(self) -> None:
        """初始化文本缓冲、跳过深度、标题缓冲和标题列表。"""
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        self._heading_tag: str | None = None
        self._heading_parts: list[str] = []
        self.headings: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """处理开始标签：维护跳过深度、标题状态并在块级元素前插入换行。"""
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag in self._HEADING_TAGS and self._heading_tag is None:
            self._heading_tag = tag
            self._heading_parts = []
        if tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """把自闭合标签同时按开始和结束标签处理。"""
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        """处理结束标签：收尾当前标题，并在块级元素后插入换行。"""
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            if self._skip_depth:
                self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == self._heading_tag:
            text = _clean_inline("".join(self._heading_parts))
            if text:
                self.headings.append(text)
            self._heading_tag = None
            self._heading_parts = []
        if tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        """收集正文文本；处于标题标签内时同步写入标题缓冲。"""
        if self._skip_depth:
            return
        self._parts.append(data)
        if self._heading_tag is not None:
            self._heading_parts.append(data)

    def get_text(self) -> str:
        """清洗各行横向空白和空行，返回规范化后的正文文本。"""
        lines: list[str] = []
        for line in "".join(self._parts).splitlines():
            cleaned = _clean_inline(line)
            if cleaned:
                lines.append(cleaned)
        return "\n".join(lines)


def _clean_inline(text: str) -> str:
    """合并连续空格并去掉行首尾空白。"""
    return re.sub("[ \\t\\r\\f\\v]+", " ", text).strip()


def _local_name(tag: str) -> str:
    """去掉 XML 命名空间前缀并返回小写的本地标签名。"""
    return tag.rsplit("}", 1)[-1].lower()


def _find_first(root: ET.Element, name: str) -> ET.Element | None:
    """在 XML 子树中按本地标签名查找第一个元素。"""
    for element in root.iter():
        if _local_name(element.tag) == name:
            return element
    return None


def _read_opf_path(archive: zipfile.ZipFile) -> str:
    """从 META-INF/container.xml 读取 OPF 包描述文件路径。"""
    try:
        container = ET.fromstring(archive.read("META-INF/container.xml"))
    except (KeyError, ET.ParseError) as exc:
        raise EpubError("无法读取 META-INF/container.xml，可能不是有效的 EPUB。") from exc
    rootfile = _find_first(container, "rootfile")
    if rootfile is None or not rootfile.get("full-path"):
        raise EpubError("container.xml 中没有找到 OPF 文件路径。")
    return rootfile.get("full-path", "")


def _read_metadata(package: ET.Element) -> tuple[str, str]:
    """从 OPF 元数据中读取书名和作者，缺省时返回空字符串。"""
    title = ""
    author = ""
    for element in package.iter():
        name = _local_name(element.tag)
        text = "".join(element.itertext()).strip()
        if name == "title" and (not title):
            title = text
        elif name == "creator" and (not author):
            author = text
    return (title, author)


def _read_spine(package: ET.Element, opf_path: str) -> list[str]:
    """按 spine 的阅读顺序解析 manifest 中指向 HTML/XHTML 的文档路径。"""
    manifest_element = _find_first(package, "manifest")
    spine_element = _find_first(package, "spine")
    if manifest_element is None or spine_element is None:
        return []
    manifest: dict[str, tuple[str, str]] = {}
    for item in manifest_element:
        if _local_name(item.tag) != "item":
            continue
        item_id = item.get("id", "")
        href = item.get("href", "")
        media_type = item.get("media-type", "")
        if item_id and href:
            manifest[item_id] = (href, media_type)
    base_dir = posixpath.dirname(opf_path)
    paths: list[str] = []
    for itemref in spine_element:
        if _local_name(itemref.tag) != "itemref":
            continue
        item_id = itemref.get("idref", "")
        item = manifest.get(item_id)
        if item is None:
            continue
        href, media_type = item
        if "html" not in media_type.lower() and (
            not href.lower().endswith((".xhtml", ".html", ".htm"))
        ):
            continue
        path = posixpath.normpath(posixpath.join(base_dir, unquote(href)))
        paths.append(path)
    return paths


def _fallback_html_paths(archive: zipfile.ZipFile) -> list[str]:
    """当 OPF 缺少有效 spine 时，回退到按名称排序的 HTML/XHTML 文件列表。"""
    paths = [
        name for name in archive.namelist() if name.lower().endswith((".xhtml", ".html", ".htm"))
    ]
    return sorted(paths)


def parse_epub(path: Path | str) -> Book:
    """解析 EPUB，返回按 spine 顺序排列的章节。"""
    source = Path(path).resolve()
    if not source.exists():
        raise EpubError(f"EPUB 文件不存在：{source}")
    if source.suffix.lower() != ".epub":
        raise EpubError(f"文件扩展名不是 .epub：{source}")
    raw = source.read_bytes()
    book_id = hashlib.sha1(raw).hexdigest()[:16]
    try:
        with zipfile.ZipFile(source) as archive:
            opf_path = _read_opf_path(archive)
            try:
                package = ET.fromstring(archive.read(opf_path))
            except KeyError as exc:
                raise EpubError(f"OPF 文件不存在：{opf_path}") from exc
            except ET.ParseError as exc:
                raise EpubError(f"OPF 文件解析失败：{opf_path}") from exc
            title, author = _read_metadata(package)
            title = title or source.stem
            html_paths = _read_spine(package, opf_path) or _fallback_html_paths(archive)
            chapters: list[Chapter] = []
            seen: set[str] = set()
            for href in html_paths:
                if href in seen or href not in archive.namelist():
                    continue
                seen.add(href)
                try:
                    html = archive.read(href).decode("utf-8", errors="replace")
                except KeyError:
                    continue
                extractor = _XhtmlTextExtractor()
                extractor.feed(html)
                extractor.close()
                text = extractor.get_text()
                if not text:
                    continue
                chapter_title = extractor.headings[0] if extractor.headings else ""
                chapter_title = chapter_title or Path(href).stem
                chapters.append(
                    Chapter(index=len(chapters), title=chapter_title, href=href, text=text)
                )
    except zipfile.BadZipFile as exc:
        raise EpubError(f"无法打开 EPUB（不是有效 zip 文件）：{source}") from exc
    if not chapters:
        raise EpubError("EPUB 中没有提取到正文，请检查文件是否损坏或受 DRM 保护。")
    return Book(
        book_id=book_id, title=title, author=author, source_path=str(source), chapters=chapters
    )
