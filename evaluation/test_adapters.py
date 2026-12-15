"""离线验证常用模型协议、重排开关和检索降级，不使用真实模型或书库。"""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import httpx
import numpy as np

from app.config import ConfigError, Settings, load_settings
from app.inference.base import EmbeddingError, RerankError
from app.inference.factory import create_embedding_model, create_reranker
from app.inference.ollama import OllamaEmbedding
from app.ingestion.library import LibraryIndexer
from app.progress import progress_scope
from app.rag.service import RAGService
from app.retrieval.scope import ChapterScope


class AdapterTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.settings = Settings(
            index_dir=root / "index",
            books_dir=root / "books",
            embedding_provider="openai_compatible",
            embedding_base_url="https://embed.example/v1/",
            embedding_api_key="test-embedding",
            embedding_model="vector",
            embedding_batch_size=2,
            embedding_dimensions=2,
            rerank_provider="rerank_api",
            rerank_base_url="https://rank.example/v2",
            rerank_api_key="test-rerank",
            rerank_model="rank",
            top_k=1,
            context_mode="original",
            quality_mode="baseline",
        )
        self.requests = []
        self.reply = self.default_reply
        # 保留 httpx 的 URL 拼接、鉴权头和 JSON 编码，仅替换网络传输。
        transport = httpx.MockTransport(self.handle)
        self.enterContext(patch(
            "app.inference.compatible.Client",
            side_effect=lambda **kwargs: self.enterContext(httpx.Client(transport=transport, **kwargs)),
        ))

    def handle(self, request):
        self.requests.append(request)
        return self.reply(request)

    def default_reply(self, request):
        body = json.loads(request.content)
        if request.url.path == "/v1/embeddings":
            rows = [
                {"index": i, "embedding": [3, 4] if "鲸鱼" in text else [0, 2]}
                for i, text in enumerate(body["input"])
            ]
            return httpx.Response(200, json={"data": rows[::-1]})
        return httpx.Response(200, json={"results": [
            {"index": 1, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.1},
        ][:body["top_n"]]})

    def test_embedding_order_batching_and_raw_query(self):
        model = create_embedding_model(self.settings)
        self.assertEqual(model.embed_documents([]).shape, (0, 2))
        vectors = model.embed_documents(["鲸鱼", "森林", "松鼠"])
        np.testing.assert_allclose(vectors, [[0.6, 0.8], [0, 1], [0, 1]])
        np.testing.assert_allclose(model.embed_query("鲸鱼"), [0.6, 0.8])
        self.assertEqual(len(self.requests), 3)
        req = self.requests[-1]
        self.assertEqual(str(req.url), "https://embed.example/v1/embeddings")
        self.assertEqual(req.headers["Authorization"], "Bearer test-embedding")
        self.assertEqual(json.loads(req.content), {"model": "vector", "input": ["鲸鱼"]})
        other = create_embedding_model(replace(self.settings, embedding_model="another"))
        self.assertNotEqual(model.signature, other.signature)

    def test_embedding_invalid_data(self):
        model = create_embedding_model(self.settings)
        row = {"index": 0, "embedding": [1, 2]}
        for rows in ([], [row, row], [row, {"index": 1, "embedding": [0, 0]}],
                     [row, {"index": 1, "embedding": [1, 2, 3]}]):
            with self.subTest(rows=rows), self.assertRaises(EmbeddingError):
                self.reply = lambda req: httpx.Response(200, json={"data": rows})
                model.embed_documents(["a", "b"])

    def test_rerank_batch_and_top_n(self):
        model = create_reranker(self.settings)
        ranked = model.rerank("问题", ["甲", "乙"], top_n=1)
        self.assertEqual([(r.index, r.relevance_score) for r in ranked], [(1, 0.9)])
        self.assertEqual(len(self.requests), 1)
        req = self.requests[0]
        self.assertEqual(str(req.url), "https://rank.example/v2/rerank")
        self.assertEqual(req.headers["Authorization"], "Bearer test-rerank")
        self.assertEqual(json.loads(req.content), {
            "model": "rank", "query": "问题", "documents": ["甲", "乙"], "top_n": 1,
        })

    def test_rerank_rejects_incomplete_duplicate_or_invalid_results(self):
        model = create_reranker(self.settings)
        row = {"index": 0, "relevance_score": 0.7}
        for rows in ([row], [row, row], [row, {"index": 1, "relevance_score": -1}],
                     [row, {"index": 2, "relevance_score": 0.1}]):
            with self.subTest(rows=rows), self.assertRaises(RerankError):
                self.reply = lambda req: httpx.Response(200, json={"results": rows})
                model.rerank("问题", ["甲", "乙"])

    def test_switch_and_legacy_config(self):
        config = self.settings.index_dir.parent / "config.toml"
        config.write_text("[rerank]\nenabled = false\n")
        settings = load_settings(config_file=config)
        self.assertFalse(settings.rerank_enabled)
        settings.validate_rerank()
        self.assertIsNone(create_reranker(settings))
        config.write_text('[rerank]\nprovider = "ollama_qwen3"\n')
        self.assertTrue(load_settings(config_file=config).rerank_enabled)
        config.write_text('[rerank]\nenabled = "false"\n')
        with self.assertRaises(ConfigError):
            load_settings(config_file=config)

    def test_disabled_vulkan_keeps_ollama_loaded(self):
        transport = Mock()
        transport.post.return_value = {"embeddings": [[3, 4]]}
        settings = replace(self.settings, rerank_enabled=False, rerank_provider="llamacpp_vulkan_qwen3")
        OllamaEmbedding(settings, transport).embed_query("问题")
        self.assertEqual(transport.post.call_args.args[1]["keep_alive"], settings.model_keep_alive)

    def library(self, **changes):
        library = self.enterContext(LibraryIndexer(replace(self.settings, **changes), report=Mock()))
        book = self.settings.index_dir.parent / "故事.txt"
        book.write_text("第一章 海洋\n鲸鱼生活在海洋里。\n第二章 森林\n松鼠生活在森林里。", encoding="utf-8")
        library.sync(book)
        return library

    def test_disabled_never_creates_reranker(self):
        library = self.library(rerank_enabled=False, rerank_api_key="")
        with patch("app.ingestion.library.create_reranker") as factory:
            result = library.load_retriever().search("鲸鱼", 1)
            factory.assert_not_called()
        self.assertEqual(result[0].score_method, "rrf")
        self.assertTrue(all(req.url.host == "embed.example" for req in self.requests))

    def test_switch_reuses_index(self):
        first = self.library(rerank_enabled=False)
        first.close()
        self.requests.clear()
        second = self.library(rerank_enabled=True)
        self.assertEqual(first.pipeline_signature, second.pipeline_signature)
        self.assertEqual(self.requests, [])
        self.assertEqual(second.load_retriever().search("鲸鱼", 1)[0].score_method, "rerank_api")

    def test_init_failure_preserves_search(self):
        library = self.library(rerank_api_key="")
        messages = []
        with progress_scope(messages.append):
            result = library.load_retriever().search("鲸鱼", 1)
        self.assertEqual(result[0].score_method, "rrf")
        self.assertTrue(any("重排警告" in m and "RERANK_API_KEY" in m for m in messages))

    def test_outage_then_recovery_with_real_chroma(self):
        library = self.library()
        llm = Mock()
        llm.chat.return_value = "答案"
        service = RAGService.from_library(library, llm)
        for failure in (httpx.ReadTimeout("timeout"), httpx.ConnectError("offline"),
                        httpx.Response(503), httpx.Response(200, text="not JSON"),
                        httpx.Response(200, json={"results": []})):
            def reply(request):
                if request.url.host == "embed.example":
                    return self.default_reply(request)
                if isinstance(failure, Exception):
                    raise failure
                return failure

            self.reply = reply
            messages = []
            with self.subTest(failure=failure), progress_scope(messages.append):
                answer = service.ask("鲸鱼")
                self.assertTrue(answer.used_llm)
                self.assertEqual(len(answer.sources), 1)
                hit = answer.sources[0]
                self.assertEqual(hit.chunk.chapter_index, 0)
                self.assertEqual(hit.score_method, "rrf")
                self.assertEqual(hit.score, hit.fusion_score)
                self.assertTrue(any("重排警告" in m and "RRF" in m for m in messages))
        self.reply = self.default_reply
        hit = service.ask("鲸鱼").sources[0]
        self.assertEqual(hit.score_method, "rerank_api")
        self.assertEqual(hit.chunk.chapter_index, 1)

    def test_evaluation_distinguishes_rrf_from_rerank(self):
        from evaluation.run import ObservedRetriever, evaluate

        service = RAGService.from_library(self.library(rerank_enabled=False), Mock())
        service.llm.chat.return_value = "鲸鱼生活在海洋里。[1]"
        observed = ObservedRetriever(service.retriever)
        service.retriever = observed
        result = evaluate(service, observed, {
            "id": "offline", "question": "鲸鱼", "chapter_titles": ["第一章 海洋"],
            "answer_terms": [], "evidence_terms": ["鲸鱼"],
        })
        self.assertEqual(result["retrieved"], 1)
        self.assertTrue(result["evidence_in_retrieved"])
        self.assertEqual(result["reranked"], 0)
        self.assertIsNone(result["evidence_in_reranked"])

    def test_fallback_keeps_scope_and_does_not_hide_embedding_errors(self):
        library = self.library()
        retriever = library.load_retriever()
        self.reply = lambda req: (self.default_reply(req) if req.url.host == "embed.example"
                                  else httpx.Response(500))
        with self.assertLogs("app.progress", level="WARNING"):
            hits = retriever.search("鲸鱼", 2, scope=ChapterScope("第一章", max_chapter_index=0))
        self.assertEqual([hit.chunk.chapter_index for hit in hits], [0])
        self.reply = lambda req: httpx.Response(500)
        with self.assertRaises(EmbeddingError):
            retriever.search("鲸鱼", 1)

    def test_auto_with_only_three_env_fields_per_service(self):
        from app.inference.endpoints import chat_base_url

        root = self.settings.index_dir.parent
        config, env = root / "config.toml", root / ".env"
        config.write_text("[rerank]\nenabled = true\n")
        env.write_text(
            "LLM_BASE_URL=https://chat.example\nLLM_API_KEY=test\nLLM_MODEL=chat\n"
            "EMBEDDING_BASE_URL=https://embed.example\nEMBEDDING_API_KEY=test\nEMBEDDING_MODEL=vector\n"
            "RERANK_BASE_URL=https://api.cohere.com\nRERANK_API_KEY=test\nRERANK_MODEL=rank\n"
        )
        with patch.dict("os.environ", {}, clear=True):
            settings = load_settings(env_file=env, config_file=config)
        self.assertEqual(chat_base_url(settings.llm_base_url), "https://chat.example/v1")
        embedder = create_embedding_model(settings)
        self.assertEqual(embedder.dimensions, 2)
        np.testing.assert_allclose(embedder.embed_query("鲸鱼"), [0.6, 0.8])
        result = create_reranker(settings).rerank("鲸鱼", ["甲", "乙"])
        self.assertEqual(result[0].index, 1)
        self.assertEqual([str(req.url) for req in self.requests], [
            "https://embed.example/v1/embeddings", "https://embed.example/v1/embeddings",
            "https://api.cohere.com/v2/rerank",
        ])

    def test_auto_full_urls_and_signature_match_explicit(self):
        from app.inference.endpoints import chat_base_url

        auto = replace(
            self.settings, embedding_provider="auto", embedding_dimensions=None,
            embedding_base_url="https://embed.example/v1/embeddings/",
            rerank_provider="auto", rerank_base_url="https://rank.example/v2/rerank",
        )
        self.assertEqual(chat_base_url("https://host/api/v1/chat/completions/"), "https://host/api/v1")
        model = create_embedding_model(auto)
        self.assertEqual(model.signature, create_embedding_model(self.settings).signature)
        create_reranker(auto).rerank("问题", ["甲", "乙"])
        self.assertEqual([r.url.path for r in self.requests], ["/v1/embeddings", "/v2/rerank"])

    def test_auto_ollama_same_index_and_native_rerank(self):
        settings = Settings(embedding_api_key="local", rerank_api_key="local")
        with patch("app.inference.ollama.OllamaTransport.post") as post:
            post.return_value = {"embeddings": [[1, 2, 3]]}
            model = create_embedding_model(settings)
            self.assertEqual(model.dimensions, 3)
            self.assertEqual(post.call_args.args[0], "/api/embed")
            old = create_embedding_model(replace(
                settings, embedding_provider="ollama", embedding_dimensions=3
            ))
            self.assertEqual(model.signature, old.signature)
            post.return_value = {"logprobs": [{
                "token": "yes", "logprob": -0.3,
                "top_logprobs": [{"token": "no", "logprob": -1.3}],
            }]}
            result = create_reranker(settings).rerank("问题", ["文档"])
            self.assertEqual(post.call_args.args[0], "/api/generate")
            self.assertEqual(result[0].score_method, "exact_yes_no")

    def test_auto_only_retries_missing_routes_and_reuses_success(self):
        settings = replace(self.settings, rerank_provider="auto", rerank_base_url="https://rank.example")
        self.reply = lambda req: (httpx.Response(404) if req.url.path.startswith("/v1/")
                                  else self.default_reply(req))
        model = create_reranker(settings)
        for _ in range(2):
            model.rerank("问题", ["甲", "乙"])
        self.assertEqual([r.url.path for r in self.requests], ["/v1/rerank", "/rerank", "/rerank"])
        self.assertTrue(all(r.url.host == "rank.example" for r in self.requests))

    def test_auto_does_not_retry_model_auth_or_server_errors(self):
        settings = replace(self.settings, embedding_provider="auto", embedding_dimensions=None,
                           embedding_base_url="https://embed.example")
        for status in (401, 403, 404, 429, 503):
            self.requests.clear()
            self.reply = lambda req: httpx.Response(status, json={"error": "model not found"})
            with self.subTest(status=status), self.assertRaises(EmbeddingError):
                create_embedding_model(settings)
            self.assertEqual(len(self.requests), 1)

    def test_auto_dimension_change_requires_reindex(self):
        settings = replace(self.settings, embedding_provider="auto", embedding_dimensions=None)
        with LibraryIndexer(settings, report=Mock()) as first:
            self.assertFalse(len(first.load_retriever()))
            self.assertFalse(self.requests)
            book = settings.index_dir.parent / "sample.txt"
            book.write_text("鲸鱼生活在海洋中。", encoding="utf-8")
            first.sync(book)
            self.assertEqual(first.embedder.dimensions, 2)
            self.assertEqual(len(self.requests), 2)
        self.reply = lambda req: httpx.Response(200, json={
            "data": [{"index": 0, "embedding": [1, 2, 3]}],
        })
        with LibraryIndexer(settings, report=Mock()) as second:
            with self.assertRaisesRegex(RuntimeError, "/ingest all"):
                second.load_retriever()
            self.assertEqual(second.embedder.dimensions, 3)
            second.sync()
            self.assertEqual(len(second.load_retriever()), 1)
            self.assertEqual(len(self.requests), 4)
