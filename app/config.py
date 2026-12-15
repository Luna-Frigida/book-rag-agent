"""配置加载。

``.env`` 只保存三组模型连接信息（BASE_URL / API_KEY / MODEL）；
所有非敏感运行参数统一来自 ``config.toml``。进程环境变量可覆盖
``.env`` 中的连接字段，方便容器化部署，但不能覆盖 ``config.toml`` 中的非连接参数。
"""

from __future__ import annotations
import math
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "config.toml"
_ENV_CONNECTION_KEYS = (
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "EMBEDDING_MODEL",
    "RERANK_BASE_URL",
    "RERANK_API_KEY",
    "RERANK_MODEL",
)


class ConfigError(RuntimeError):
    """配置缺失或不合法。"""


@dataclass(frozen=True)
class Settings:
    """项目运行配置的不可变快照：连接字段来自 .env，其余参数来自 config.toml。"""

    llm_model_id: str = ""
    llm_api_key: str = field(default="", repr=False)
    llm_base_url: str = ""
    llm_timeout: float = 60.0
    llm_temperature: float = 0.2
    embedding_api_key: str = field(default="", repr=False)
    embedding_provider: str = "auto"
    embedding_model: str = "qwen3-embedding:0.6b"
    embedding_base_url: str = "http://127.0.0.1:11434"
    embedding_dimensions: int | None = None
    embedding_batch_size: int = 8
    embedding_timeout: float = 180.0
    rerank_enabled: bool = True
    rerank_provider: str = "auto"
    rerank_model: str = "B-A-M-N/qwen3-reranker-0.6b-fp16:latest"
    rerank_base_url: str = "http://127.0.0.1:11434"
    rerank_api_key: str = field(default="", repr=False)
    rerank_timeout: float = 180.0
    rerank_num_gpu: int = 0
    rerank_strict: bool = False
    rerank_vulkan_server: Path | None = None
    rerank_model_file: Path | None = None
    rerank_vulkan_device: str = "Vulkan0"
    model_context_length: int = 4096
    model_keep_alive: str = "10m"
    chroma_dir: Path | None = None
    chroma_collection: str = "books"
    books_dir: Path = PROJECT_ROOT / "data" / "books"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    top_k: int = 20
    retrieval_k: int = 20
    rerank_k: int = 8
    rrf_constant: int = 60
    max_context_chars: int = 12000
    context_mode: str = "llamaindex"
    quality_mode: str = "enhanced"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    max_history_messages: int = 6
    min_similarity: float = 0.0

    def __post_init__(self) -> None:
        """校验数值范围、枚举取值、路径和集合命名等配置约束。"""
        for name in ("llm_timeout", "embedding_timeout", "rerank_timeout", "llm_temperature"):
            if not math.isfinite(getattr(self, name)):
                raise ConfigError(f"config.toml 中的 {name} 必须是有限数字。")
        if self.chunk_size < 50:
            raise ConfigError("config.toml 的 [rag].chunk_size 至少为 50。")
        if not 0 <= self.chunk_overlap <= self.chunk_size // 3:
            raise ConfigError(
                "config.toml 的 [rag].chunk_overlap 必须在 0 到 chunk_size 的 1/3 之间。"
            )
        if self.embedding_batch_size <= 0 or (
            self.embedding_dimensions is not None and self.embedding_dimensions <= 0
        ):
            raise ConfigError(
                "config.toml 的 [embedding].dimensions 和 [embedding].batch_size 必须大于 0。"
            )
        if not -1 <= self.min_similarity <= 1:
            raise ConfigError("config.toml 的 [rag].min_similarity 必须在 -1 到 1 之间。")
        if (
            self.top_k <= 0
            or self.retrieval_k <= 0
            or self.max_context_chars <= 0
            or (self.max_history_messages < 0)
        ):
            raise ConfigError(
                "config.toml 的 [rag] 中检索数量、上下文预算必须大于 0，max_history_messages 不能为负数。"
            )
        if self.rerank_k <= 0 or self.rrf_constant <= 0:
            raise ConfigError("config.toml 的 [rag].rerank_k 和 [rag].rrf_constant 必须大于 0。")
        if self.context_mode not in {"llamaindex", "original"}:
            raise ConfigError("config.toml 的 [rag].context_mode 只能设为 llamaindex 或 original。")
        if self.quality_mode not in {"enhanced", "baseline"}:
            raise ConfigError("config.toml 的 [rag].quality_mode 只能设为 enhanced 或 baseline。")
        if self.rerank_num_gpu < 0 or self.model_context_length < 256:
            raise ConfigError(
                "config.toml 的 [rerank].num_gpu 不能为负数，[local_model].context_length 至少为 256。"
            )
        if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{1,38}[a-zA-Z0-9]", self.chroma_collection):
            raise ConfigError(
                "config.toml 的 [chroma].collection 必须为 3–40 位字母、数字、下划线或短横线，首尾为字母或数字。"
            )
        for name in ("llm_timeout", "embedding_timeout", "rerank_timeout"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"config.toml 的 {name} 必须是大于 0 的有限数字。")

    @property
    def llm_model(self) -> str:
        """与 .env 中 LLM_MODEL 对应的别名。"""
        return self.llm_model_id

    @property
    def index_file(self) -> Path:
        """返回 JSON 索引清单的文件路径。"""
        return self.index_dir / "index.json"

    @property
    def embedding_cache_file(self) -> Path:
        """旧版 SQLite 路径，仅供兼容旧代码；新流程只使用 Chroma。"""
        return self.index_dir / "embeddings.sqlite3"

    @property
    def chroma_path(self) -> Path:
        """返回 Chroma 持久化目录；未单独配置时位于 index_dir/chroma。"""
        return self.chroma_dir if self.chroma_dir is not None else self.index_dir / "chroma"

    def ensure_data_dirs(self) -> None:
        """创建书籍目录和索引目录，保证后续读写路径存在。"""
        self.books_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def validate_llm(self) -> None:
        """要求 LLM 的 BASE_URL、API_KEY 和 MODEL 三项完整配置。"""
        self._require_connection("LLM", self.llm_base_url, self.llm_api_key, self.llm_model_id)

    def validate_embedding(self) -> None:
        """校验 Embedding provider 及对应的三项连接配置完整。"""
        if not self.embedding_provider or not self.embedding_provider.strip():
            raise ConfigError("config.toml 的 [embedding].provider 不能为空。")
        self._require_connection(
            "EMBEDDING", self.embedding_base_url, self.embedding_api_key, self.embedding_model
        )

    def validate_rerank(self) -> None:
        """校验 Rerank provider 及对应的三项连接配置完整。"""
        if not self.rerank_enabled:
            return
        if not self.rerank_provider or not self.rerank_provider.strip():
            raise ConfigError("config.toml 的 [rerank].provider 不能为空。")
        self._require_connection(
            "RERANK", self.rerank_base_url, self.rerank_api_key, self.rerank_model
        )

    @staticmethod
    def _require_connection(prefix: str, base_url: str, api_key: str, model: str) -> None:
        """检查一组连接字段是否全部非空，并列出缺失的字段名。"""
        missing = [
            f"{prefix}_{name}"
            for name, value in (("BASE_URL", base_url), ("API_KEY", api_key), ("MODEL", model))
            if not value or not value.strip()
        ]
        if missing:
            names = "、".join(missing)
            raise ConfigError(
                f"缺少 {names}，请在项目根目录的 .env 中为 {prefix} 配置完整的 BASE_URL、API_KEY 和 MODEL。"
            )


def _load_env_file(path: Path, *, required: bool) -> dict[str, str]:
    """读取 .env；本地模型也必须填写非空占位密钥。"""
    values: dict[str, str] = {}
    if path.exists():
        try:
            raw = dotenv_values(path, encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            raise ConfigError(f"无法读取 {path}：{exc}") from exc
        for key in _ENV_CONNECTION_KEYS:
            value = raw.get(key)
            if value is not None:
                values[key] = str(value).strip()
    elif required:
        raise ConfigError(f"环境配置文件不存在：{path}")
    for key in _ENV_CONNECTION_KEYS:
        if key in os.environ:
            values[key] = os.environ[key].strip()
    return values


def _read_config_file(path: Path, *, required: bool) -> dict[str, Any]:
    """读取并解析 TOML 配置文件；文件缺失、语法错误或结构错误时抛出 ConfigError。"""
    if not path.exists():
        if required:
            raise ConfigError(f"配置文件不存在：{path}")
        return {}
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"无法解析 {path}：{exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} 必须是 TOML 表。")
    return data


def _section(data: dict[str, Any], name: str, path: Path) -> dict[str, Any]:
    """读取指定 TOML 配置表，并确认其类型是表而非普通值。"""
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise ConfigError(f"[{name}] 必须是 TOML 表（{path.name}）。")
    return value


def _check_keys(section: dict[str, Any], allowed: set[str], table: str, path: Path) -> None:
    """拒绝配置表中的未知键，防止拼写错误被静默忽略。"""
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ConfigError(f"[{table}] 包含未知配置项：{', '.join(unknown)}（{path.name}）。")


def _toml_str(section: dict[str, Any], key: str, default: str, table: str, path: Path) -> str:
    """读取字符串配置并去除首尾空白；缺失时返回默认值。"""
    if key not in section:
        return default
    value = section[key]
    if not isinstance(value, str):
        raise ConfigError(f"[{table}].{key} 必须是字符串（{path.name}）。")
    return value.strip()


def _toml_int(
    section: dict[str, Any],
    key: str,
    default: int,
    table: str,
    path: Path,
    minimum: int | None = None,
) -> int:
    """读取整数配置，拒绝布尔值并校验可选的最小值。"""
    if key not in section:
        return default
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"[{table}].{key} 必须是整数（{path.name}）。")
    if minimum is not None and value < minimum:
        raise ConfigError(f"[{table}].{key} 不能小于 {minimum}，当前值为 {value}（{path.name}）。")
    return value


def _toml_float(section: dict[str, Any], key: str, default: float, table: str, path: Path) -> float:
    """读取有限浮点数配置，接受整数但拒绝布尔值和 NaN/Inf。"""
    if key not in section:
        return default
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"[{table}].{key} 必须是数字（{path.name}）。")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"[{table}].{key} 必须是有限数字（{path.name}）。")
    return number


def _toml_bool(section: dict[str, Any], key: str, default: bool, table: str, path: Path) -> bool:
    """读取布尔配置；缺失时返回默认值，其他类型报错。"""
    if key not in section:
        return default
    value = section[key]
    if not isinstance(value, bool):
        raise ConfigError(f"[{table}].{key} 必须为 true 或 false（{path.name}）。")
    return value


def _toml_path(
    section: dict[str, Any], key: str, table: str, path: Path, base: Path
) -> Path | None:
    """读取可选路径配置，展开用户目录并把相对路径解析到配置目录。"""
    if key not in section:
        return None
    value = section[key]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"[{table}].{key} 必须是非空字符串（{path.name}）。")
    candidate = Path(value.strip()).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()


def _resolve_path(
    section: dict[str, Any], key: str, default: str, table: str, path: Path, base: Path
) -> Path:
    """读取必填路径配置；未填写时使用相对于配置目录的默认路径。"""
    if key not in section:
        return (base / default).resolve()
    value = section[key]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"[{table}].{key} 必须是非空字符串（{path.name}）。")
    candidate = Path(value.strip()).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()


def _load_from_files(env_path: Path, config_path: Path) -> Settings:
    """合并 .env 连接字段与 config.toml 非敏感参数，构造经过校验的 Settings。"""
    env = _load_env_file(env_path, required=False)
    data = _read_config_file(config_path, required=False)
    base = config_path.resolve().parent
    llm = _section(data, "llm", config_path)
    embedding = _section(data, "embedding", config_path)
    rerank = _section(data, "rerank", config_path)
    local_model = _section(data, "local_model", config_path)
    paths = _section(data, "paths", config_path)
    chroma = _section(data, "chroma", config_path)
    rag = _section(data, "rag", config_path)
    unknown_tables = sorted(
        set(data) - {"llm", "embedding", "rerank", "local_model", "paths", "chroma", "rag"}
    )
    if unknown_tables:
        raise ConfigError(f"{config_path.name} 包含未知配置表：{', '.join(unknown_tables)}。")
    _check_keys(llm, {"timeout", "temperature"}, "llm", config_path)
    _check_keys(
        embedding, {"provider", "dimensions", "batch_size", "timeout"}, "embedding", config_path
    )
    _check_keys(
        rerank,
        {
            "provider",
            "timeout",
            "enabled",
            "num_gpu",
            "strict",
            "vulkan_server",
            "model_file",
            "vulkan_device",
        },
        "rerank",
        config_path,
    )
    _check_keys(local_model, {"context_length", "keep_alive"}, "local_model", config_path)
    _check_keys(paths, {"books_dir", "index_dir", "chroma_dir"}, "paths", config_path)
    _check_keys(chroma, {"collection"}, "chroma", config_path)
    _check_keys(
        rag,
        {
            "top_k",
            "retrieval_k",
            "rerank_k",
            "rrf_constant",
            "max_context_chars",
            "context_mode",
            "quality_mode",
            "chunk_size",
            "chunk_overlap",
            "max_history_messages",
            "min_similarity",
        },
        "rag",
        config_path,
    )
    return Settings(
        llm_model_id=env.get("LLM_MODEL", ""),
        llm_api_key=env.get("LLM_API_KEY", ""),
        llm_base_url=env.get("LLM_BASE_URL", ""),
        llm_timeout=_toml_float(llm, "timeout", 60.0, "llm", config_path),
        llm_temperature=_toml_float(llm, "temperature", 0.2, "llm", config_path),
        embedding_api_key=env.get("EMBEDDING_API_KEY", ""),
        embedding_provider=_toml_str(embedding, "provider", "auto", "embedding", config_path),
        embedding_model=env.get("EMBEDDING_MODEL", ""),
        embedding_base_url=env.get("EMBEDDING_BASE_URL", ""),
        embedding_dimensions=(
            _toml_int(embedding, "dimensions", 0, "embedding", config_path, minimum=1)
            if "dimensions" in embedding else None
        ),
        embedding_batch_size=_toml_int(
            embedding, "batch_size", 8, "embedding", config_path, minimum=1
        ),
        embedding_timeout=_toml_float(embedding, "timeout", 180.0, "embedding", config_path),
        # 旧配置没有 enabled 字段，保留原有重排行为。
        rerank_enabled=_toml_bool(rerank, "enabled", True, "rerank", config_path),
        rerank_provider=_toml_str(rerank, "provider", "auto", "rerank", config_path),
        rerank_model=env.get("RERANK_MODEL", ""),
        rerank_base_url=env.get("RERANK_BASE_URL", ""),
        rerank_api_key=env.get("RERANK_API_KEY", ""),
        rerank_timeout=_toml_float(rerank, "timeout", 180.0, "rerank", config_path),
        rerank_num_gpu=_toml_int(rerank, "num_gpu", 0, "rerank", config_path, minimum=0),
        rerank_strict=_toml_bool(rerank, "strict", False, "rerank", config_path),
        rerank_vulkan_server=_toml_path(rerank, "vulkan_server", "rerank", config_path, base),
        rerank_model_file=_toml_path(rerank, "model_file", "rerank", config_path, base),
        rerank_vulkan_device=_toml_str(rerank, "vulkan_device", "Vulkan0", "rerank", config_path),
        model_context_length=_toml_int(
            local_model, "context_length", 4096, "local_model", config_path, minimum=256
        ),
        model_keep_alive=_toml_str(local_model, "keep_alive", "10m", "local_model", config_path),
        chroma_dir=_toml_path(paths, "chroma_dir", "paths", config_path, base),
        chroma_collection=_toml_str(chroma, "collection", "books", "chroma", config_path),
        books_dir=_resolve_path(paths, "books_dir", "data/books", "paths", config_path, base),
        index_dir=_resolve_path(paths, "index_dir", "data/index", "paths", config_path, base),
        top_k=_toml_int(rag, "top_k", 20, "rag", config_path, minimum=1),
        retrieval_k=_toml_int(rag, "retrieval_k", 20, "rag", config_path, minimum=1),
        rerank_k=_toml_int(rag, "rerank_k", 8, "rag", config_path, minimum=1),
        rrf_constant=_toml_int(rag, "rrf_constant", 60, "rag", config_path, minimum=1),
        max_context_chars=_toml_int(rag, "max_context_chars", 12000, "rag", config_path, minimum=1),
        context_mode=_toml_str(rag, "context_mode", "llamaindex", "rag", config_path).lower(),
        quality_mode=_toml_str(rag, "quality_mode", "enhanced", "rag", config_path).lower(),
        chunk_size=_toml_int(rag, "chunk_size", 1000, "rag", config_path, minimum=1),
        chunk_overlap=_toml_int(rag, "chunk_overlap", 150, "rag", config_path, minimum=0),
        max_history_messages=_toml_int(
            rag, "max_history_messages", 6, "rag", config_path, minimum=0
        ),
        min_similarity=_toml_float(rag, "min_similarity", 0.0, "rag", config_path),
    )


def load_settings(
    env_file: Path | str | None = None,
    config_file: Path | str | None = None,
    *,
    require_files: bool = False,
) -> Settings:
    """加载 ``.env`` 与 ``config.toml`` 并生成不可变配置对象。

    默认读取项目根目录下的两个文件。测试或嵌入使用时可显式传入临时路径；
    显式传入的文件不存在时抛出 :class:`ConfigError`。
    """
    env_path = Path(env_file) if env_file is not None else DEFAULT_ENV_FILE
    config_path = Path(config_file) if config_file is not None else DEFAULT_CONFIG_FILE
    if (env_file is not None or require_files) and (not env_path.exists()):
        raise ConfigError(f"环境配置文件不存在：{env_path}")
    if (config_file is not None or require_files) and (not config_path.exists()):
        raise ConfigError(f"配置文件不存在：{config_path}")
    return _load_from_files(env_path, config_path)
