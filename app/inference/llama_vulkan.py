"""通过 llama.cpp 的 Vulkan 后端运行本地 Qwen3 GGUF 重排模型。

每次重排临时启动独立的 llama-server，关闭 Flash Attention 并强制全部层加载到指定
Vulkan GPU，推理完成后立即释放显存，避免与向量模型争抢显卡。"""

from __future__ import annotations
import os
import re
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import httpx
from ..config import ConfigError, Settings
from ..progress import report_progress
from ..prompts import EMBEDDING_QUERY_INSTRUCTION, qwen3_rerank_prompt
from .base import RerankError, RerankResult
from .ollama import score_yes_no


class LlamaVulkanReranker:
    """调用本地 llama.cpp Vulkan 服务完成 Qwen3 重排，适用于专用 GPU 重排。"""

    def __init__(self, settings: Settings) -> None:
        """校验服务器、Vulkan 运行库、重排权重和 GPU 设备配置。"""
        settings.validate_rerank()
        self.settings = settings
        server = settings.rerank_vulkan_server
        self.model_file = settings.rerank_model_file
        if server is None or not server.is_file():
            raise ConfigError(
                "[rerank].vulkan_server 必须指向已安装的 llama-server.exe（config.toml）。"
            )
        if self.model_file is None or not self.model_file.is_file():
            raise ConfigError(
                "[rerank].model_file 必须指向已安装的 Qwen3 重排权重（config.toml）。"
            )
        self.server = server.resolve()
        self.backend = self.server.parent / "vulkan" / "ggml-vulkan.dll"
        if not self.backend.is_file() or not re.fullmatch(
            "Vulkan\\d+", settings.rerank_vulkan_device
        ):
            raise ConfigError(
                "缺少 Vulkan 运行库，或 [rerank].vulkan_device 不是有效的 Vulkan 设备名（config.toml）。"
            )

    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[RerankResult]:
        """校验输入后在独立 GPU 会话中逐条计算 yes/no 概率并排序。"""
        if not query.strip() or any(
            (not isinstance(doc, str) or not doc.strip() for doc in documents)
        ):
            raise ValueError("重排查询和文档必须为非空文本。")
        if top_n is not None and top_n <= 0:
            raise ValueError("top_n 必须大于 0。")
        if not documents:
            return []
        results = []
        with self._gpu_session() as client:
            for index, document in enumerate(documents):
                prompt = qwen3_rerank_prompt(EMBEDDING_QUERY_INSTRUCTION, query, document)
                try:
                    response = client.post(
                        "/completion",
                        json={
                            "prompt": prompt,
                            "n_predict": 1,
                            "n_probs": 20,
                            "stream": False,
                            "cache_prompt": False,
                            "temperature": 0,
                            "top_k": 0,
                            "top_p": 1.0,
                            "min_p": 0.0,
                            "repeat_penalty": 1.0,
                        },
                    )
                    if response.is_error:
                        detail = response.json().get("error", {})
                        message = (
                            detail.get("message", "") if isinstance(detail, dict) else str(detail)
                        )
                        raise RerankError(f"HTTP {response.status_code}：{message[:300]}")
                    result = response.json()
                    if result.get("truncated"):
                        raise RerankError("超出模型上下文")
                    results.append(
                        score_yes_no(
                            {"logprobs": result.get("completion_probabilities")},
                            index,
                            self.settings.rerank_strict,
                        )
                    )
                except RerankError as error:
                    raise RerankError(f"Vulkan GPU 重排片段 {index + 1} 失败：{error}") from error
                except (httpx.HTTPError, ValueError, AttributeError) as error:
                    raise RerankError(
                        f"Vulkan GPU 重排请求失败（片段 {index + 1}）：{type(error).__name__}"
                    ) from error
        results.sort(key=lambda item: (-item.relevance_score, item.index))
        return results if top_n is None else results[:top_n]

    @contextmanager
    def _gpu_session(self) -> Iterator[httpx.Client]:
        """上下文管理器：临时启动 Vulkan 重排进程、等待加载完成并在退出时释放显存。"""
        device = self.settings.rerank_vulkan_device
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = str(listener.getsockname()[1])
        api_key = self.settings.rerank_api_key
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.upper().startswith("LLAMA_ARG_")
        }
        env["GGML_BACKEND_PATH"] = str(self.backend)
        env["PATH"] = str(self.backend.parent) + os.pathsep + env.get("PATH", "")
        env.pop("GGML_VK_ALLOW_SYSMEM_FALLBACK", None)
        command = [
            str(self.server),
            "--model",
            str(self.model_file.resolve()),
            "--alias",
            self.settings.rerank_model,
            "--host",
            "127.0.0.1",
            "--port",
            port,
            "--api-key",
            api_key,
            "--device",
            device,
            "--gpu-layers",
            "all",
            "--fit",
            "off",
            "--flash-attn",
            "off",
            "--no-cache-prompt",
            "--no-context-shift",
            "--ctx-size",
            str(self.settings.model_context_length),
            "--parallel",
            "1",
            "--offline",
            "--no-webui",
            "--log-verbosity",
            "4",
        ]
        with tempfile.TemporaryDirectory(prefix="books-rerank-") as directory:
            log = Path(directory) / "runner.log"
            try:
                with log.open("wb") as stream:
                    process = subprocess.Popen(
                        command,
                        env=env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
            except OSError as error:
                raise RerankError(f"无法启动 Vulkan GPU 重排程序：{error.strerror}") from error
            try:
                with httpx.Client(
                    base_url=f"http://127.0.0.1:{port}",
                    trust_env=False,
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=self.settings.rerank_timeout,
                ) as client:
                    layers = _wait_for_gpu(
                        client, process, log, device, self.settings.rerank_timeout
                    )
                    report_progress("重排设备", f"{device}，{layers}/{layers} 层已加载到 GPU")
                    yield client
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def _wait_for_gpu(
    client: httpx.Client, process: subprocess.Popen, log: Path, device: str, timeout: float
) -> int:
    """轮询本地服务与启动日志，确认模型的全部层已加载到指定 Vulkan 设备。"""
    deadline = time.monotonic() + timeout
    while process.poll() is None and time.monotonic() < deadline:
        try:
            if client.get("/health", timeout=0.5).status_code == 200:
                startup = log.read_text(encoding="utf-8", errors="replace")
                loaded = re.findall("offloaded (\\d+)/(\\d+) layers to GPU", startup)
                device_loaded = f"using device {device} " in startup
                if loaded and device_loaded:
                    offloaded, total = map(int, loaded[-1])
                    if offloaded == total and total > 0:
                        return total
                raise RerankError(f"无法确认重排模型的全部层已加载到 {device}")
        except httpx.RequestError:
            pass
        time.sleep(0.1)
    startup = log.read_text(encoding="utf-8", errors="replace")
    errors = [
        line.strip()
        for line in startup.splitlines()
        if re.search("error|failed|out of memory", line, re.I)
    ]
    detail = f"：{errors[-1][:220]}" if errors else ""
    if process.poll() is not None:
        raise RerankError(f"Vulkan GPU 重排进程启动失败（退出码 {process.returncode}）{detail}")
    raise RerankError(f"Vulkan GPU 重排加载超时（{timeout:g} 秒）{detail}")
