from __future__ import annotations

import csv
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from knowledge_generation import (
    LOCAL_LLM_PROVIDERS,
    UnifiedLLMBackend,
    build_entity_embedding_text,
    chunk_section_path as shared_chunk_section_path,
    collect_entity_vector_records,
    entity_identity_key as shared_entity_identity_key,
    entity_identity_key_from_parts as shared_entity_identity_key_from_parts,
    extracted_entities,
    entity_description as shared_entity_description,
    entity_name as shared_entity_name,
    entity_type as shared_entity_type,
    record_original_chunk_ids as shared_record_original_chunk_ids,
)


def workspace_fulltext_index_name(workspace: str) -> str:
    return "entity_name_fulltext_idx"


def _strip_wrapping_quotes(value: str) -> str:
    text = str(value or "").strip()
    if len(text) < 2:
        return text
    quote_pairs = {
        '"': '"',
        "'": "'",
        "“": "”",
        "‘": "’",
        "`": "`",
    }
    closing = quote_pairs.get(text[0])
    if closing and text[-1] == closing:
        return text[1:-1].strip()
    return text


def _chunk_section_path(chunk: dict[str, Any]) -> str:
    return shared_chunk_section_path(chunk)


def _chunk_prev_id(chunk: dict[str, Any]) -> str:
    return str(chunk.get("prev_id", "")).strip()


def _chunk_next_id(chunk: dict[str, Any]) -> str:
    return str(chunk.get("next_id", "")).strip()


def _chunk_heading_context(chunk: dict[str, Any]) -> str:
    lines: list[str] = []
    for raw_line in str(chunk.get("text", "")).splitlines():
        line = raw_line.strip()
        if not line:
            if lines:
                continue
            continue
        if line.startswith("#"):
            lines.append(line)
            continue
        break
    return " ".join(lines)


def _entity_name(entity: dict[str, Any]) -> str:
    return shared_entity_name(entity)


def _entity_type(entity: dict[str, Any]) -> str:
    return shared_entity_type(entity)


def _entity_key(entity: dict[str, Any]) -> str:
    return shared_entity_identity_key(entity)


def _entity_description(entity: dict[str, Any]) -> str:
    return shared_entity_description(entity)


def _relationship_weight(rel: dict[str, Any]) -> float:
    value = rel.get("weight", 1.0)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 1.0
    return parsed if parsed > 0 else 1.0


QUESTION_ANALYSIS_PROMPT = """你是飞行手册问答系统中的查询解析器。

请将用户问题解析为 JSON，格式如下：
{
  "keywords": ["关键词1", "关键词2"],
  "focus_entities": ["实体1", "实体2"],
  "question_type": "procedure|description|warning|parameter|other",
  "intent": "一句话描述用户问题意图"
}

要求：
1. 只能输出 JSON
2. keywords 应尽量短，优先提取飞行部件、动作、状态、参数、告警词
3. 如果问题涉及流程顺序，question_type 设为 procedure
4. 如果无法确定，question_type 设为 other
"""

LOCAL_RESEARCH_RELATION_WEIGHTS = {
    "warns_about": 1.15,
    "limited_to": 1.08,
    "causes": 1.05,
    "has_value": 1.0,
    "applies_when": 0.98,
    "used_for": 0.9,
    "part_of": 0.82,
    "next_step": 0.72,
}

LOCAL_RESEARCH_ENTITY_WEIGHTS = {
    "step": 1.18,
    "procedure_step": 1.18,
    "scenario": 0.98,
    "scenario_group": 0.92,
    "procedure_condition": 1.08,
    "condition": 1.05,
    "procedure_outcome": 1.04,
    "outcome": 1.02,
    "statement": 0.96,
    "warning": 1.02,
    "parameter_entity": 1.05,
    "parameter_value": 0.96,
    "procedure_action": 0.86,
    "procedure_context": 0.88,
    "procedure_scenario": 0.9,
    "parameter_context": 0.9,
    "section_heading": 0.85,
    "一级标题实体": 0.58,
    "二级标题实体": 0.94,
    "三级标题实体": 1.16,
    "程序名称实体": 1.08,
    "步骤实体": 1.14,
    "条件实体": 1.02,
    "情景实体": 0.92,
    "参数实体": 0.9,
}

ANSWER_PROMPT_TEMPLATE = """你是一名飞行操作问答助手。你必须仅依据给定证据回答，不允许引入外部知识。

用户问题：
{question}

问题解析：
{analysis_json}

实体表（CSV）：
```csv
{entities_csv}
```

关系表（CSV）：
```csv
{relations_csv}
```

文本证据表（CSV）：
```csv
{chunks_csv}
```

回答要求：
1. 使用中文回答
2. 优先依据步骤顺序、警告、限制、参数作答
3. 如果证据不足，明确指出“当前证据不足”
4. 不要在回答正文中输出 `Source Chunks`、`chunk_id` 或其他溯源字段
5. 不得编造手册中不存在的信息
"""


@dataclass(slots=True)
class QueryAnalysis:
    keywords: list[str]
    focus_entities: list[str]
    question_type: str
    intent: str


@dataclass(slots=True)
class AnswerResult:
    answer: str
    analysis: QueryAnalysis
    anchor_items: list[dict[str, Any]]
    evidence_chunk_ids: list[str]
    evidence_sentences: list[dict[str, Any]]
    entities_csv: str
    relations_csv: str
    chunks_csv: str
    entity_chunks_csv: str
    relation_chunks_csv: str
    graph_mode: str
    graph_mode_detail: str
    research_mode: str
    research_mode_detail: str
    elapsed_ms: int


class ZhipuLLMClient:
    LOCAL_EMBEDDING_PROVIDERS = LOCAL_LLM_PROVIDERS

    def __init__(
        self,
        api_key: str | None,
        chat_model: str,
        embedding_model: str,
        chat_provider: str = "zhipu",
        embedding_provider: str | None = None,
        ollama_base_url: str | None = None,
    ) -> None:
        self.chat_provider = str(chat_provider or "ollama").strip().lower() or "ollama"
        self.chat_model = UnifiedLLMBackend.normalize_chat_model(chat_model)
        self.embedding_model = embedding_model
        self.embedding_provider = str(
            embedding_provider or os.environ.get("POH_EMBEDDING_PROVIDER", "ollama")
        ).strip().lower()
        self.ollama_base_url = str(
            ollama_base_url or os.environ.get("POH_OLLAMA_BASE_URL", "http://localhost:11434")
        ).strip().rstrip("/")
        default_batch_size = (
            16 if self.embedding_provider in self.LOCAL_EMBEDDING_PROVIDERS else 64
        )
        batch_size = default_batch_size
        batch_size_text = str(os.environ.get("POH_EMBEDDING_BATCH_SIZE", "")).strip()
        if batch_size_text:
            try:
                batch_size = max(1, int(batch_size_text))
            except ValueError:
                batch_size = default_batch_size
        self.embedding_batch_size = batch_size
        self.backend = UnifiedLLMBackend(
            api_key=api_key,
            chat_provider=self.chat_provider,
            chat_model=self.chat_model,
            embedding_provider=self.embedding_provider,
            embedding_model=self.embedding_model,
            ollama_base_url=self.ollama_base_url,
            embedding_batch_size=self.embedding_batch_size,
        )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return self.backend.embed_texts(texts)

    def analyze_question(self, question: str) -> QueryAnalysis:
        try:
            messages = [
                {"role": "system", "content": QUESTION_ANALYSIS_PROMPT},
                {"role": "user", "content": question},
            ]
            content = self.backend.chat(
                messages,
                temperature=0.1,
                response_format_json=True,
                max_tokens=1024,
                timeout=120,
                thinking={"type": "disabled"},
            )
            payload = UnifiedLLMBackend.parse_json_payload(content)
            return QueryAnalysis(
                keywords=[str(x).strip() for x in payload.get("keywords", []) if str(x).strip()],
                focus_entities=[
                    str(x).strip() for x in payload.get("focus_entities", []) if str(x).strip()
                ],
                question_type=str(payload.get("question_type", "other")).strip() or "other",
                intent=str(payload.get("intent", "")).strip(),
            )
        except Exception:
            return self._fallback_analysis(question)

    def generate_answer(
        self,
        question: str,
        analysis: QueryAnalysis,
        entities_csv: str,
        relations_csv: str,
        chunks_csv: str,
    ) -> str:
        prompt = ANSWER_PROMPT_TEMPLATE.format(
            question=question,
            analysis_json=json.dumps(asdict(analysis), ensure_ascii=False, indent=2),
            entities_csv=entities_csv,
            relations_csv=relations_csv,
            chunks_csv=chunks_csv,
        )
        return self.backend.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=2048,
            timeout=180,
            thinking={"type": "disabled"},
        ).strip()

    def _fallback_analysis(self, question: str) -> QueryAnalysis:
        tokens = [
            token
            for token in re.split(r"[\s,，。；;：:（）()、]+", question)
            if token and len(token) > 1
        ]
        return QueryAnalysis(
            keywords=tokens[:6],
            focus_entities=tokens[:3],
            question_type="procedure" if any(word in question for word in ["步骤", "下一步", "如何"]) else "other",
            intent=question,
        )

class FaissIndexBuilder:
    def __init__(
        self,
        api_key: str | None,
        embedding_model: str,
        *,
        chat_model: str | None = None,
        chat_provider: str = "zhipu",
        embedding_provider: str | None = None,
        ollama_base_url: str | None = None,
    ) -> None:
        resolved_chat_model = (
            str(chat_model or os.environ.get("POH_CHAT_MODEL", "glm-5")).strip()
            or "glm-5"
        )
        self.client = ZhipuLLMClient(
            api_key=api_key,
            chat_model=resolved_chat_model,
            embedding_model=embedding_model,
            chat_provider=chat_provider,
            embedding_provider=embedding_provider,
            ollama_base_url=ollama_base_url,
        )
        self.embedding_model = embedding_model
        self.embedding_batch_size = max(1, int(getattr(self.client, "embedding_batch_size", 64)))

    def write_vector_records(self, records: list[dict[str, Any]], output_dir: str) -> dict[str, Any]:
        return self._write_records(records, Path(output_dir).expanduser().resolve())

    def _write_records(self, records: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
        output_root = output_dir.expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)

        if not records:
            self._write_metadata_atomically(
                output_root / "faiss_metadata.json",
                {
                    "model_name": self.embedding_model,
                    "dimension": 0,
                    "count": 0,
                    "records": [],
                },
            )
            return {"dimension": 0, "count": 0}

        embeddings = self._embed_record_texts(records)
        faiss.normalize_L2(embeddings)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(np.asarray(embeddings, dtype="float32"))

        faiss.write_index(index, str(output_root / "faiss.index"))
        self._write_metadata_atomically(
            output_root / "faiss_metadata.json",
            {
                "model_name": self.embedding_model,
                "dimension": int(embeddings.shape[1]),
                "count": len(records),
                "records": records,
            },
        )
        return {
            "dimension": int(embeddings.shape[1]),
            "count": len(records),
        }

    def _embed_record_texts(self, records: list[dict[str, Any]]) -> np.ndarray:
        if not records:
            return np.asarray([], dtype="float32").reshape(0, 0)

        batches: list[np.ndarray] = []
        for start in range(0, len(records), self.embedding_batch_size):
            batch = records[start : start + self.embedding_batch_size]
            texts = [str(record.get("embedding_text", "")).strip() for record in batch]
            batch_embeddings = self.client.embed_texts(texts)
            batches.append(np.asarray(batch_embeddings, dtype="float32"))

        return np.concatenate(batches, axis=0)

    @staticmethod
    def _write_metadata_atomically(path: Path, payload: dict[str, Any]) -> None:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)


class EntityVectorStore:
    def __init__(self, index_path: str, metadata_path: str) -> None:
        self.index_path = str(index_path)
        self.metadata_path = str(metadata_path)
        self.index = faiss.read_index(self.index_path)
        metadata = json.loads(Path(self.metadata_path).read_text(encoding="utf-8"))
        self.records = list(metadata.get("records", []))
        if self.index.ntotal != len(self.records):
            raise ValueError(
                f"向量索引与元数据数量不一致: ntotal={self.index.ntotal}, records={len(self.records)}"
            )

    def search(self, query_embeddings: np.ndarray, top_k: int) -> list[list[dict[str, Any]]]:
        queries = np.asarray(query_embeddings, dtype="float32")
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        if queries.size == 0 or self.index.ntotal == 0:
            return [[] for _ in range(len(queries))]
        faiss.normalize_L2(queries)
        scores, indices = self.index.search(queries, max(1, int(top_k)))
        results: list[list[dict[str, Any]]] = []
        for row_scores, row_indices in zip(scores, indices):
            row: list[dict[str, Any]] = []
            for score, index in zip(row_scores, row_indices):
                if int(index) < 0 or int(index) >= len(self.records):
                    continue
                row.append(
                    {
                        "record": self.records[int(index)],
                        "score": float(score),
                    }
                )
            results.append(row)
        return results


class Neo4jGraphAdapter:
    def __init__(self, uri: str, username: str, password: str, workspace: str) -> None:
        from neo4j import GraphDatabase

        uri = _strip_wrapping_quotes(uri)
        username = _strip_wrapping_quotes(username)
        password = _strip_wrapping_quotes(password)
        self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self.workspace = workspace

    def close(self) -> None:
        self.driver.close()

    def degree(self, item_id: str, item_type: str, entity_type: str | None = None) -> int:
        with self.driver.session() as session:
            result = session.run(
                self._node_match_query(item_type, entity_type) + " RETURN COUNT { (n)--() } AS degree",
                item_id=item_id,
                entity_type=entity_type,
            )
            row = result.single()
            return int(row["degree"]) if row else 0

    def first_hop(
        self,
        item_id: str,
        item_type: str,
        entity_type: str | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
        node_query = self._node_match_query(item_type, entity_type)
        cypher = node_query + """
        OPTIONAL MATCH (n)-[r]-(m)
        RETURN
          labels(n) AS node_labels,
          properties(n) AS node_props,
          labels(m) AS neighbor_labels,
          properties(m) AS neighbor_props,
          type(r) AS rel_type,
          properties(r) AS rel_props,
          COUNT { (n)--() } AS degree
        """
        node_record: dict[str, Any] | None = None
        neighbors: list[dict[str, Any]] = []
        chunk_ids: set[str] = set()

        with self.driver.session() as session:
            for record in session.run(cypher, item_id=item_id, entity_type=entity_type):
                if node_record is None:
                    props = dict(record["node_props"])
                    node_type = props.get("entity_type") or props.get("type") or ",".join(record["node_labels"])
                    node_record = {
                        "node_id": props.get("entity_name") or props.get("entity_id") or props.get("step_id") or item_id,
                        "node_type": node_type,
                        "description": props.get("description") or props.get("text", ""),
                        "degree": int(record["degree"]),
                    }
                    node_chunk_ids = self._collect_chunk_ids_from_props(props)
                    chunk_ids.update(node_chunk_ids)
                    node_record["chunk_ids"] = sorted(node_chunk_ids)
                neighbor_props = record["neighbor_props"]
                if neighbor_props:
                    neighbor_chunk_ids = self._collect_chunk_ids_from_props(dict(neighbor_props))
                    edge_chunk_ids = (
                        self._collect_chunk_ids_from_props(dict(record["rel_props"]))
                        if record["rel_props"]
                        else set()
                    )
                    neighbor_id = (
                        neighbor_props.get("entity_name")
                        or neighbor_props.get("entity_id")
                        or neighbor_props.get("step_id")
                        or neighbor_props.get("chunk_id")
                    )
                    neighbors.append(
                        {
                            "node_id": neighbor_id,
                            "node_type": neighbor_props.get("entity_type") or neighbor_props.get("type") or ",".join(record["neighbor_labels"]),
                            "description": neighbor_props.get("description") or neighbor_props.get("text", ""),
                            "edge_source": record["rel_props"].get("source") if record["rel_props"] else item_id,
                            "edge_target": record["rel_props"].get("target") if record["rel_props"] else neighbor_id,
                            "edge_type": record["rel_type"],
                            "edge_description": record["rel_props"].get("description", "") if record["rel_props"] else "",
                            "edge_keywords": (
                                [record["rel_props"].get("keyword", "")]
                                if record["rel_props"] and record["rel_props"].get("keyword")
                                else []
                            ),
                            "edge_relation_key": record["rel_props"].get("relation_key", "") if record["rel_props"] else "",
                            "chunk_ids": sorted(neighbor_chunk_ids),
                            "edge_chunk_ids": sorted(edge_chunk_ids),
                            "edge_weight": _relationship_weight(dict(record["rel_props"])) if record["rel_props"] else 1.0,
                            "degree": self.degree(
                                neighbor_id,
                                "entity",
                                str(neighbor_props.get("entity_type", "")).strip() or None,
                            ),
                        }
                    )
                    chunk_ids.update(neighbor_chunk_ids)
                    chunk_ids.update(edge_chunk_ids)

        if node_record is None:
            node_record = {"node_id": item_id, "node_type": item_type, "description": "", "degree": 0, "chunk_ids": []}
        return node_record, neighbors, sorted(filter(None, chunk_ids))

    def _collect_chunk_ids_from_props(self, props: dict[str, Any]) -> set[str]:
        chunk_ids: set[str] = set()
        values = props.get("original_chunk_ids", [])
        if isinstance(values, list):
            chunk_ids.update(str(item).strip() for item in values if str(item).strip())
        elif isinstance(values, str) and values.strip():
            chunk_ids.add(values.strip())
        single = props.get("original_chunk_id")
        if isinstance(single, str) and single.strip():
            chunk_ids.add(single.strip())
        for key in ("primary_chunk_id", "source_chunk_id", "evidence_chunk_id", "chunk_id"):
            value = props.get(key)
            if isinstance(value, str) and value.strip():
                chunk_ids.add(value.strip())
        return chunk_ids

    @staticmethod
    def _is_chinese_text(text: str) -> bool:
        return bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", str(text or "")))

    def search_labels(self, query: str, limit: int = 20) -> list[str]:
        query_text = str(query or "").strip()
        if not query_text:
            return []

        index_name = workspace_fulltext_index_name(self.workspace)
        with self.driver.session() as session:
            try:
                if self._is_chinese_text(query_text):
                    records = session.run(
                        f"""
                        CALL db.index.fulltext.queryNodes($index_name, $search_query) YIELD node, score
                        WHERE node.entity_name IS NOT NULL
                        WITH node.entity_name AS label, score,
                             CASE
                                 WHEN node.entity_name = $query_text THEN score + 1000
                                 WHEN node.entity_name CONTAINS $query_text THEN score + 500
                                 ELSE score
                             END AS final_score
                        RETURN label
                        ORDER BY final_score DESC, label ASC
                        LIMIT $limit
                        """,
                        index_name=index_name,
                        search_query=query_text,
                        query_text=query_text,
                        limit=limit,
                    )
                else:
                    records = session.run(
                        f"""
                        CALL db.index.fulltext.queryNodes($index_name, $search_query) YIELD node, score
                        WHERE node.entity_name IS NOT NULL
                        WITH node.entity_name AS label, toLower(node.entity_name) AS label_lower, score,
                             CASE
                                 WHEN toLower(node.entity_name) = $query_lower THEN score + 1000
                                 WHEN toLower(node.entity_name) STARTS WITH $query_lower THEN score + 500
                                 WHEN toLower(node.entity_name) CONTAINS $query_lower THEN score + 100
                                 ELSE score
                             END AS final_score
                        RETURN label
                        ORDER BY final_score DESC, label ASC
                        LIMIT $limit
                        """,
                        index_name=index_name,
                        search_query=f"{query_text}*",
                        query_lower=query_text.lower(),
                        limit=limit,
                    )
                labels = [str(record["label"]).strip() for record in records if str(record["label"]).strip()]
                if labels:
                    return labels
            except Exception:
                pass

            if self._is_chinese_text(query_text):
                fallback_records = session.run(
                    f"""
                    MATCH (n)
                    WHERE n.entity_name CONTAINS $query_text
                    WITH n.entity_name AS label,
                         CASE
                             WHEN n.entity_name = $query_text THEN 1000
                             WHEN n.entity_name STARTS WITH $query_text THEN 500
                             ELSE 100 - size(n.entity_name)
                         END AS score
                    RETURN label
                    ORDER BY score DESC, label ASC
                    LIMIT $limit
                    """,
                    query_text=query_text,
                    limit=limit,
                )
            else:
                fallback_records = session.run(
                    f"""
                    MATCH (n)
                    WHERE toLower(n.entity_name) CONTAINS $query_lower
                    WITH n.entity_name AS label, toLower(n.entity_name) AS label_lower,
                         CASE
                             WHEN label_lower = $query_lower THEN 1000
                             WHEN label_lower STARTS WITH $query_lower THEN 500
                             ELSE 100 - size(label)
                         END AS score
                    RETURN label
                    ORDER BY score DESC, label ASC
                    LIMIT $limit
                    """,
                    query_lower=query_text.lower(),
                    limit=limit,
                )
            return [str(record["label"]).strip() for record in fallback_records if str(record["label"]).strip()]

    def _node_match_query(self, item_type: str, entity_type: str | None = None) -> str:
        if str(item_type or "").strip().lower() == "step":
            return "MATCH (n) WHERE n.step_id = $item_id"
        if str(entity_type or "").strip():
            return "MATCH (n) WHERE n.entity_name = $item_id AND n.entity_type = $entity_type"
        return "MATCH (n) WHERE n.entity_name = $item_id"


class POHQueryEngine:
    def __init__(
        self,
        chunks_path: str,
        extracted_path: str,
        api_key: str | None,
        workspace: str = "qa_c172s_v1",
        chat_model: str = "glm-5",
        embedding_model: str = "bge-m3",
        chat_provider: str = "zhipu",
        embedding_provider: str | None = None,
        ollama_base_url: str | None = None,
        faiss_store_dir: str | None = None,
        neo4j_uri: str | None = None,
        neo4j_username: str | None = None,
        neo4j_password: str | None = None,
    ) -> None:
        self.chunks_path = str(chunks_path)
        self.workspace = workspace
        self.chunks = {
            chunk["chunk_id"]: chunk
            for chunk in json.loads(Path(chunks_path).read_text(encoding="utf-8"))
        }
        self.extracted = json.loads(Path(extracted_path).read_text(encoding="utf-8"))
        entities = [entity for entity in extracted_entities(self.extracted) if _entity_name(entity)]
        self.entity_map = {
            _entity_key(entity): entity
            for entity in entities
            if _entity_key(entity)
        }
        self.entity_name_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for entity in entities:
            self.entity_name_map[_entity_name(entity)].append(entity)
        self.client = ZhipuLLMClient(
            api_key=api_key,
            chat_model=chat_model,
            embedding_model=embedding_model,
            chat_provider=chat_provider,
            embedding_provider=embedding_provider,
            ollama_base_url=ollama_base_url,
        )
        self.graph_mode = "图检索模式"
        self.graph_mode_detail = "图检索尚未初始化。"
        self.entity_vector_store = self._build_entity_vector_store(faiss_store_dir)
        self.graph = self._build_graph_adapter(neo4j_uri, neo4j_username, neo4j_password)

    def graph_local_research(self, question: str, top_k: int = 5) -> AnswerResult:
        started = time.perf_counter()
        analysis, payload = self._prepare_graph_local_research(question, top_k=top_k)
        answer = self.client.generate_answer(
            question,
            analysis,
            payload["entities_csv"],
            payload["relations_csv"],
            payload["chunks_csv"],
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return self._build_result(
            answer=answer,
            analysis=analysis,
            payload=payload,
            research_mode="Graph Local Research",
            research_mode_detail="LLM 问题解析 + 实体向量余弦召回锚点 + Neo4j 一跳图扩展 + chunk 重排 + 大模型生成答案。",
            elapsed_ms=elapsed_ms,
        )

    def close(self) -> None:
        if isinstance(self.graph, Neo4jGraphAdapter):
            self.graph.close()

    def _prepare_graph_local_research(
        self,
        question: str,
        *,
        top_k: int,
    ) -> tuple[QueryAnalysis, dict[str, Any]]:
        if self.graph is None:
            raise ValueError("未配置或未连接 Neo4j，无法执行 Graph Local Research。")
        analysis = self.client.analyze_question(question)
        anchor_candidates = self._retrieve_graph_anchor_records(question, analysis, top_k=top_k)
        payload = self._assemble_retrieval_payload(
            question=question,
            analysis=analysis,
            anchor_candidates=anchor_candidates,
            top_k=top_k,
        )
        return analysis, payload

    def _build_graph_adapter(
        self,
        neo4j_uri: str | None,
        neo4j_username: str | None,
        neo4j_password: str | None,
    ) -> Neo4jGraphAdapter | None:
        uri = neo4j_uri or os.environ.get("NEO4J_URI")
        username = neo4j_username or os.environ.get("NEO4J_USERNAME")
        password = neo4j_password or os.environ.get("NEO4J_PASSWORD")
        if uri and username and password:
            try:
                adapter = Neo4jGraphAdapter(uri, username, password, self.workspace)
                self.graph_mode = "图数据库模式"
                self.graph_mode_detail = f"已连接 Neo4j 图数据库：{uri}"
                return adapter
            except Exception as exc:
                self.graph_mode = "图检索不可用"
                self.graph_mode_detail = f"Neo4j 连接失败：{exc}"
                return None
        self.graph_mode = "图检索不可用"
        self.graph_mode_detail = "未配置 Neo4j。"
        return None

    def _build_entity_vector_store(self, faiss_store_dir: str | None) -> EntityVectorStore | None:
        candidate_dirs: list[Path] = []
        if faiss_store_dir:
            candidate_dirs.append(Path(faiss_store_dir).expanduser().resolve())
        candidate_dirs.append(Path(self.chunks_path).expanduser().resolve().parent)

        seen: set[Path] = set()
        for directory in candidate_dirs:
            if directory in seen:
                continue
            seen.add(directory)
            index_path = directory / "faiss.index"
            metadata_path = directory / "faiss_metadata.json"
            if not index_path.exists() or not metadata_path.exists():
                continue
            try:
                return EntityVectorStore(str(index_path), str(metadata_path))
            except Exception:
                continue
        return None

    def _entity_by_key(self, item_id: str) -> dict[str, Any]:
        return self.entity_map.get(str(item_id or "").strip(), {})

    def _entity_by_name(self, name: str) -> dict[str, Any]:
        candidates = self.entity_name_map.get(str(name or "").strip(), [])
        if not candidates:
            return {}
        return max(
            candidates,
            key=lambda entity: (
                len(_entity_description(entity)),
                len(shared_record_original_chunk_ids(entity)),
                _entity_type(entity) != "other",
            ),
        )

    def _assemble_retrieval_payload(
        self,
        *,
        question: str,
        analysis: QueryAnalysis,
        anchor_candidates: list[dict[str, Any]],
        simple_chunk_selection: bool = False,
        top_k: int,
    ) -> dict[str, Any]:
        query_terms = self._query_terms(question, analysis)
        anchor_items: list[dict[str, Any]] = []
        chunk_scores: defaultdict[str, float] = defaultdict(float)
        collected_entities: dict[str, dict[str, Any]] = {}
        relation_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        entity_chunk_hits: Counter[str] = Counter()
        relation_chunk_hits: Counter[str] = Counter()

        for record in anchor_candidates:
            anchor, neighbors, _ = self.graph.first_hop(
                record["item_id"],
                record["item_type"],
                record.get("entity_type"),
            )
            anchor_score = self._anchor_research_score(record, anchor, analysis)
            anchor_chunk_ids = anchor.get("chunk_ids", []) or [record.get("source_chunk_id")]
            anchor_items.append(
                {
                    **record,
                    "node_type": anchor.get("node_type", ""),
                    "degree": anchor.get("degree", 0),
                    "anchor_score": anchor_score,
                    "anchor_chunk_ids": anchor_chunk_ids,
                    "neighbor_count": len(neighbors),
                }
            )
            collected_entities[anchor["node_id"]] = anchor
            self._add_weighted_chunks(
                chunk_scores,
                entity_chunk_hits,
                anchor_chunk_ids,
                anchor_score * 1.15,
            )
            for neighbor in neighbors:
                collected_entities[neighbor["node_id"]] = neighbor
                relation_score = self._relation_research_score(
                    anchor_score=anchor_score,
                    neighbor=neighbor,
                    query_terms=query_terms,
                    question_type=analysis.question_type,
                )
                relation_key = (
                    str(neighbor.get("edge_source") or anchor["node_id"]).strip(),
                    str(neighbor.get("edge_target") or neighbor["node_id"]).strip(),
                    str(neighbor.get("edge_type", "related_to")).strip().lower() or "related_to",
                )
                existing_relation = relation_map.get(relation_key)
                relation_payload = {
                    "source": relation_key[0],
                    "target": relation_key[1],
                    "type": relation_key[2],
                    "description": neighbor.get("edge_description", ""),
                    "keywords": neighbor.get("edge_keywords", []),
                    "weight": relation_score,
                }
                if existing_relation is None or relation_score > float(existing_relation.get("weight", 0.0)):
                    relation_map[relation_key] = relation_payload
                self._add_weighted_chunks(
                    chunk_scores,
                    entity_chunk_hits,
                    neighbor.get("chunk_ids", []),
                    relation_score * 0.42,
                )
                self._add_weighted_chunks(
                    chunk_scores,
                    relation_chunk_hits,
                    neighbor.get("edge_chunk_ids", []),
                    relation_score,
                )

        if simple_chunk_selection:
            entity_related_chunk_ids = self._order_chunk_ids_for_context(
                [
                    chunk_id
                    for item in anchor_items
                    for chunk_id in item.get("anchor_chunk_ids", []) or []
                    if str(chunk_id).strip()
                ]
            )
            relation_related_chunk_ids = []
            evidence_chunk_ids = [
                chunk_id
                for chunk_id in entity_related_chunk_ids
                if chunk_id in self.chunks
            ][:6]
        else:
            entity_related_chunk_ids = self._collect_related_chunks(
                chunk_scores=chunk_scores,
                chunk_hits=entity_chunk_hits,
                query_terms=query_terms,
                analysis=analysis,
                limit=max(top_k * 6, 18),
            )
            relation_related_chunk_ids = self._collect_related_chunks(
                chunk_scores=chunk_scores,
                chunk_hits=relation_chunk_hits,
                query_terms=query_terms,
                analysis=analysis,
                limit=max(top_k * 6, 18),
            )
            candidate_chunk_ids = self._order_chunk_ids_for_context(
                entity_related_chunk_ids + relation_related_chunk_ids
            )
            evidence_chunk_ids = self._rerank_chunks(
                chunk_scores=chunk_scores,
                query_terms=query_terms,
                analysis=analysis,
                anchor_items=anchor_items,
                entity_chunk_hits=entity_chunk_hits,
                relation_chunk_hits=relation_chunk_hits,
                limit=6,
                candidate_chunk_ids=candidate_chunk_ids,
            )
        collected_relations = sorted(relation_map.values(), key=lambda item: item["weight"], reverse=True)
        entities_csv = self._to_csv(
            ["node_id", "node_type", "degree", "description"],
            [
                {
                    "node_id": key,
                    "node_type": value.get("node_type", ""),
                    "degree": value.get("degree", 0),
                    "description": value.get("description", ""),
                }
                for key, value in collected_entities.items()
            ],
        )
        relations_csv = self._to_csv(
            ["source", "target", "type", "weight", "description", "keywords"],
            collected_relations[:20],
        )
        chunks_csv = self._to_csv(
            ["chunk_id", "prev_id", "next_id", "section_path", "entity_hits", "relation_hits", "text"],
            [
                {
                    "chunk_id": cid,
                    "prev_id": _chunk_prev_id(self.chunks[cid]),
                    "next_id": _chunk_next_id(self.chunks[cid]),
                    "section_path": _chunk_section_path(self.chunks[cid]),
                    "entity_hits": entity_chunk_hits.get(cid, 0),
                    "relation_hits": relation_chunk_hits.get(cid, 0),
                    "text": self.chunks[cid].get("text", ""),
                }
                for cid in evidence_chunk_ids
                if cid in self.chunks
            ],
        )
        entity_chunks_csv = self._to_csv(
            ["chunk_id", "entity_hits", "section_path", "text"],
            [
                {
                    "chunk_id": cid,
                    "entity_hits": entity_chunk_hits.get(cid, 0),
                    "section_path": _chunk_section_path(self.chunks[cid]),
                    "text": self.chunks[cid].get("text", ""),
                }
                for cid in entity_related_chunk_ids
                if cid in self.chunks
            ],
        )
        relation_chunks_csv = self._to_csv(
            ["chunk_id", "relation_hits", "section_path", "text"],
            [
                {
                    "chunk_id": cid,
                    "relation_hits": relation_chunk_hits.get(cid, 0),
                    "section_path": _chunk_section_path(self.chunks[cid]),
                    "text": self.chunks[cid].get("text", ""),
                }
                for cid in relation_related_chunk_ids
                if cid in self.chunks
            ],
        )
        return {
            "query_terms": query_terms,
            "anchor_items": sorted(anchor_items, key=lambda item: item["anchor_score"], reverse=True),
            "evidence_chunk_ids": evidence_chunk_ids,
            "collected_relations": collected_relations,
            "entities_csv": entities_csv,
            "relations_csv": relations_csv,
            "chunks_csv": chunks_csv,
            "entity_chunks_csv": entity_chunks_csv,
            "relation_chunks_csv": relation_chunks_csv,
        }

    def _build_result(
        self,
        *,
        answer: str,
        analysis: QueryAnalysis,
        payload: dict[str, Any],
        research_mode: str,
        research_mode_detail: str,
        elapsed_ms: int,
    ) -> AnswerResult:
        return AnswerResult(
            answer=answer,
            analysis=analysis,
            anchor_items=payload["anchor_items"],
            evidence_chunk_ids=payload["evidence_chunk_ids"],
            evidence_sentences=[],
            entities_csv=payload["entities_csv"],
            relations_csv=payload["relations_csv"],
            chunks_csv=payload["chunks_csv"],
            entity_chunks_csv=payload["entity_chunks_csv"],
            relation_chunks_csv=payload["relation_chunks_csv"],
            graph_mode=self.graph_mode,
            graph_mode_detail=self.graph_mode_detail,
            research_mode=research_mode,
            research_mode_detail=research_mode_detail,
            elapsed_ms=elapsed_ms,
        )

    def _anchor_research_score(
        self,
        record: dict[str, Any],
        anchor: dict[str, Any],
        analysis: QueryAnalysis,
    ) -> float:
        base = float(record["retrieval_score"]) + float(anchor.get("degree", 0)) * 0.12
        node_type = str(anchor.get("node_type", "")).strip().lower()
        type_weight = LOCAL_RESEARCH_ENTITY_WEIGHTS.get(node_type, 1.0)
        if analysis.question_type == "procedure" and node_type == "procedure_action":
            type_weight *= 0.96
        if analysis.question_type in {"parameter", "warning"} and node_type in {"procedure_action", "procedure_context"}:
            type_weight *= 0.9
        return base * type_weight

    def _relation_research_score(
        self,
        anchor_score: float,
        neighbor: dict[str, Any],
        query_terms: list[str],
        question_type: str,
    ) -> float:
        neighbor_text = " ".join(
            [
                str(neighbor.get("node_id", "")).strip(),
                str(neighbor.get("node_type", "")).strip(),
                str(neighbor.get("description", "")).strip(),
                str(neighbor.get("edge_description", "")).strip(),
            ]
        )
        lexical_score = self._lexical_overlap_score(neighbor_text, query_terms)
        node_type = str(neighbor.get("node_type", "")).strip().lower()
        type_weight = LOCAL_RESEARCH_ENTITY_WEIGHTS.get(node_type, 1.0)
        if question_type == "procedure" and node_type == "procedure_action":
            type_weight *= 0.96
        relation_weight = self._local_research_relation_weight(neighbor.get("edge_type", ""), question_type)
        edge_weight = max(0.75, float(neighbor.get("edge_weight", 1.0)))
        return (
            (anchor_score * 0.46 + lexical_score * 0.72 + float(neighbor.get("degree", 0)) * 0.06)
            * type_weight
            * relation_weight
            * min(edge_weight, 1.35)
        )

    def _local_research_relation_weight(self, edge_type: str, question_type: str) -> float:
        normalized = str(edge_type or "").strip().lower()
        weight = LOCAL_RESEARCH_RELATION_WEIGHTS.get(normalized, 0.88)
        if question_type == "procedure" and normalized == "next_step":
            return 1.12
        if question_type == "procedure" and normalized == "part_of":
            return 0.74
        if question_type in {"parameter", "warning"} and normalized == "next_step":
            return 0.66
        return weight

    @staticmethod
    def _add_weighted_chunks(
        chunk_scores: defaultdict[str, float],
        chunk_hits: Counter[str],
        chunk_ids: list[str] | tuple[str, ...],
        score: float,
    ) -> None:
        if score <= 0:
            return
        for chunk_id in chunk_ids:
            cid = str(chunk_id or "").strip()
            if not cid:
                continue
            chunk_scores[cid] += float(score)
            chunk_hits[cid] += 1

    def _collect_related_chunks(
        self,
        *,
        chunk_scores: dict[str, float],
        chunk_hits: Counter[str],
        query_terms: list[str],
        analysis: QueryAnalysis,
        limit: int,
    ) -> list[str]:
        ranked: list[tuple[str, float]] = []
        for chunk_id, hit_count in chunk_hits.items():
            chunk = self.chunks.get(chunk_id)
            if not chunk:
                continue
            text = self._chunk_text(chunk_id)
            lexical_score = self._lexical_overlap_score(text, query_terms)
            heading_score = self._lexical_overlap_score(_chunk_section_path(chunk), query_terms) * 0.28
            structure_score = 0.0
            if analysis.question_type == "procedure" and re.search(r"(^|\n)\s*(\d+[.)]|[-*])", chunk.get("text", "")):
                structure_score += 0.08
            ranked.append(
                (
                    chunk_id,
                    chunk_scores.get(chunk_id, 0.0)
                    + hit_count * 0.35
                    + lexical_score * 0.9
                    + heading_score
                    + structure_score,
                )
            )
        ranked.sort(key=lambda item: item[1], reverse=True)
        return self._order_chunk_ids_for_context([chunk_id for chunk_id, _ in ranked[:limit]])

    def _query_terms(self, question: str, analysis: QueryAnalysis) -> list[str]:
        ordered_terms = analysis.focus_entities + analysis.keywords
        ordered_terms.extend(
            token
            for token in re.split(r"[\s,，。；;：:（）()、]+", question)
            if token and len(token) > 1
        )
        seen: set[str] = set()
        result: list[str] = []
        for term in ordered_terms:
            normalized = str(term).strip().lower()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            result.append(str(term).strip())
        return result[:16]

    def _term_hit_count(self, text: str, query_terms: list[str]) -> int:
        lowered = str(text or "").lower()
        hits = 0
        seen: set[str] = set()
        for term in query_terms:
            normalized = str(term or "").strip().lower()
            if not normalized or normalized in seen:
                continue
            if normalized in lowered:
                hits += 1
                seen.add(normalized)
        return hits

    def _anchor_query_coverage(
        self,
        *,
        label: str,
        source_chunk_id: str | None,
        query_terms: list[str],
    ) -> dict[str, float]:
        strong_terms = [term for term in query_terms if len(str(term).strip()) >= 4]
        chunk = self.chunks.get(str(source_chunk_id or "").strip(), {})
        context_text = " ".join(
            [
                _chunk_section_path(chunk),
                _chunk_heading_context(chunk),
            ]
        )
        label_hits = self._term_hit_count(label, query_terms)
        merged_hits = self._term_hit_count(f"{label} {context_text}", query_terms)
        strong_hits = self._term_hit_count(f"{label} {context_text}", strong_terms)
        coverage = merged_hits * 1.0 + strong_hits * 0.45 + label_hits * 0.25
        return {
            "label_hits": float(label_hits),
            "context_hits": float(max(0, merged_hits - label_hits)),
            "strong_hits": float(strong_hits),
            "coverage": float(coverage),
        }

    def _lexical_overlap_score(self, text: str, query_terms: list[str]) -> float:
        lowered = text.lower()
        hits = 0
        for term in query_terms:
            if term.lower() in lowered:
                hits += 1
        if not query_terms:
            return 0.0
        return hits / len(query_terms)

    def _prune_anchor_candidates(
        self,
        candidates: list[dict[str, Any]],
        analysis: QueryAnalysis,
        query_terms: list[str],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        deduped_by_name: dict[str, dict[str, Any]] = {}
        for candidate in sorted(candidates, key=lambda item: float(item["retrieval_score"]), reverse=True):
            label_key = str(candidate.get("item_id", "")).strip().lower()
            if not label_key:
                continue
            existing = deduped_by_name.get(label_key)
            if existing is None or float(candidate["retrieval_score"]) > float(existing["retrieval_score"]):
                deduped_by_name[label_key] = candidate

        ranked = list(deduped_by_name.values())
        if analysis.question_type != "procedure":
            return sorted(ranked, key=lambda item: item["retrieval_score"], reverse=True)[: max(top_k * 2, 8)]

        max_coverage = max(float(item.get("coverage", 0.0)) for item in ranked)
        top_score = max(float(item["retrieval_score"]) for item in ranked)
        pruned = [
            item
            for item in ranked
            if (
                float(item.get("coverage", 0.0)) >= max(1.0, max_coverage - 0.9)
                or (
                    float(item["retrieval_score"]) >= top_score * 0.96
                    and float(item.get("coverage", 0.0)) >= max(1.0, max_coverage - 1.4)
                )
            )
        ]
        pruned.sort(key=lambda item: item["retrieval_score"], reverse=True)
        return pruned[: max(top_k * 2, 8)]

    def _retrieve_graph_anchor_records(
        self,
        question: str,
        analysis: QueryAnalysis,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if self.graph is None:
            return []
        vector_ranked = self._retrieve_vector_anchor_records(question, analysis, top_k=top_k)
        if vector_ranked:
            return vector_ranked
        return self._retrieve_graph_label_anchor_records(question, analysis, top_k)

    def _retrieve_vector_anchor_records(
        self,
        question: str,
        analysis: QueryAnalysis,
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if self.entity_vector_store is None:
            return []
        query_terms = self._query_terms(question, analysis)
        seed_terms = [term for term in analysis.focus_entities + analysis.keywords if str(term).strip()]
        if not seed_terms:
            seed_terms = query_terms[:6] or [question]

        search_queries = seed_terms[:8]
        query_embeddings = self.client.embed_texts(search_queries)
        per_term_limit = max(top_k * 3, 10)
        matches = self.entity_vector_store.search(query_embeddings, top_k=per_term_limit)

        ranked: dict[str, dict[str, Any]] = {}
        for term_index, (term, rows) in enumerate(zip(search_queries, matches)):
            for row_index, row in enumerate(rows):
                record = row.get("record", {})
                label = str(record.get("entity_name") or record.get("name") or "").strip()
                if not label:
                    continue
                entity_type = str(record.get("entity_type", "")).strip()
                entity_key = str(record.get("item_id", "")).strip() or shared_entity_identity_key_from_parts(entity_type, label)
                entity = self._entity_by_key(entity_key) or self._entity_by_name(label)
                reference_text = str(record.get("embedding_text", "")).strip() or build_entity_embedding_text(entity) or label
                lexical_score = self._lexical_overlap_score(reference_text, query_terms)
                vector_score = max(0.0, float(row.get("score", 0.0)))
                exact_boost = 0.0
                lowered_term = str(term).strip().lower()
                lowered_label = label.lower()
                if lowered_label == lowered_term:
                    exact_boost += 0.38
                elif lowered_term and lowered_term in lowered_label:
                    exact_boost += 0.24
                focus_boost = 0.0
                if any(str(item).strip().lower() in reference_text.lower() for item in analysis.focus_entities):
                    focus_boost += 0.28
                rank_boost = max(0.0, 0.32 - row_index * 0.02)
                term_boost = max(0.0, 0.16 - term_index * 0.02)
                node_type = (entity_type or _entity_type(entity)).strip().lower()
                type_boost = (LOCAL_RESEARCH_ENTITY_WEIGHTS.get(node_type, 1.0) - 1.0) * 0.18
                coverage_info = self._anchor_query_coverage(
                    label=label,
                    source_chunk_id=str(record.get("source_chunk_id") or "").strip()
                    or (shared_record_original_chunk_ids(entity) or [None])[0],
                    query_terms=query_terms,
                )
                retrieval_score = (
                    vector_score * 1.35
                    + lexical_score * 0.55
                    + exact_boost
                    + focus_boost
                    + rank_boost
                    + term_boost
                    + type_boost
                    + coverage_info["coverage"] * 0.28
                )
                candidate = {
                    "item_id": label,
                    "item_type": "entity",
                    "entity_type": entity_type or _entity_type(entity),
                    "source_chunk_id": str(record.get("source_chunk_id") or "").strip() or (shared_record_original_chunk_ids(entity) or [None])[0],
                    "route_type": record.get("route_type") or entity.get("route_type"),
                    "template_type": record.get("template_type") or entity.get("template_type"),
                    "score": vector_score,
                    "lexical_score": lexical_score,
                    "retrieval_score": retrieval_score,
                    "reference_text": reference_text,
                    **coverage_info,
                }
                existing = ranked.get(entity_key)
                if existing is None or float(candidate["retrieval_score"]) > float(existing["retrieval_score"]):
                    ranked[entity_key] = candidate

        if not ranked:
            return []
        return self._prune_anchor_candidates(list(ranked.values()), analysis, query_terms, top_k=top_k)

    def _retrieve_graph_label_anchor_records(
        self,
        question: str,
        analysis: QueryAnalysis,
        top_k: int,
    ) -> list[dict[str, Any]]:
        query_terms = self._query_terms(question, analysis)
        seed_terms = [term for term in analysis.focus_entities + analysis.keywords if str(term).strip()]
        if not seed_terms:
            seed_terms = query_terms[:6] or [question]

        ranked: dict[str, dict[str, Any]] = {}
        per_term_limit = max(top_k * 2, 8)
        for term_index, term in enumerate(seed_terms[:8]):
            labels = self.graph.search_labels(str(term).strip(), limit=per_term_limit)
            for label_index, label in enumerate(labels):
                entity = self._entity_by_name(label)
                reference_text = build_entity_embedding_text(entity) if entity else label
                lexical_score = self._lexical_overlap_score(reference_text, query_terms)
                exact_boost = 0.0
                lowered_term = str(term).strip().lower()
                lowered_label = str(label).strip().lower()
                if lowered_label == lowered_term:
                    exact_boost += 0.45
                elif lowered_term and lowered_term in lowered_label:
                    exact_boost += 0.28
                focus_boost = 0.0
                if any(str(item).strip().lower() in reference_text.lower() for item in analysis.focus_entities):
                    focus_boost += 0.35
                rank_boost = max(0.0, 0.36 - label_index * 0.03)
                term_boost = max(0.0, 0.18 - term_index * 0.02)
                node_type = _entity_type(entity).strip().lower()
                type_boost = (LOCAL_RESEARCH_ENTITY_WEIGHTS.get(node_type, 1.0) - 1.0) * 0.2
                coverage_info = self._anchor_query_coverage(
                    label=label,
                    source_chunk_id=(shared_record_original_chunk_ids(entity) or [None])[0],
                    query_terms=query_terms,
                )
                retrieval_score = (
                    lexical_score * 0.82
                    + exact_boost
                    + focus_boost
                    + rank_boost
                    + term_boost
                    + type_boost
                    + coverage_info["coverage"] * 0.3
                )
                candidate = {
                    "item_id": label,
                    "item_type": "entity",
                    "entity_type": _entity_type(entity),
                    "source_chunk_id": (shared_record_original_chunk_ids(entity) or [None])[0],
                    "route_type": entity.get("route_type"),
                    "template_type": entity.get("template_type"),
                    "score": rank_boost + term_boost,
                    "lexical_score": lexical_score,
                    "retrieval_score": retrieval_score,
                    "reference_text": reference_text,
                    **coverage_info,
                }
                existing = ranked.get(shared_entity_identity_key(entity) or label)
                if existing is None or float(candidate["retrieval_score"]) > float(existing["retrieval_score"]):
                    ranked[shared_entity_identity_key(entity) or label] = candidate

        if not ranked:
            return []
        return self._prune_anchor_candidates(list(ranked.values()), analysis, query_terms, top_k=top_k)

    def _chunk_text(self, chunk_id: str) -> str:
        chunk = self.chunks.get(chunk_id, {})
        return " ".join(
            [
                _chunk_section_path(chunk),
                str(chunk.get("text", "")),
            ]
        )

    def _order_chunk_ids_for_context(self, chunk_ids: list[str]) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set()
        for chunk_id in chunk_ids:
            cid = str(chunk_id).strip()
            if not cid or cid in seen:
                continue
            seen.add(cid)
            deduped.append(cid)

        position = {cid: index for index, cid in enumerate(deduped)}
        chunk_set = set(deduped)
        ordered: list[str] = []
        consumed: set[str] = set()

        heads = [
            cid
            for cid in deduped
            if _chunk_prev_id(self.chunks.get(cid, {})) not in chunk_set
        ]

        for head in heads:
            current = head
            local_seen: set[str] = set()
            while current and current in chunk_set and current not in consumed and current not in local_seen:
                ordered.append(current)
                consumed.add(current)
                local_seen.add(current)
                current = _chunk_next_id(self.chunks.get(current, {}))

        for cid in sorted((item for item in deduped if item not in consumed), key=lambda item: position[item]):
            ordered.append(cid)

        return ordered

    def _rerank_chunks(
        self,
        chunk_scores: dict[str, float],
        query_terms: list[str],
        analysis: QueryAnalysis,
        anchor_items: list[dict[str, Any]],
        entity_chunk_hits: Counter[str],
        relation_chunk_hits: Counter[str],
        limit: int,
        candidate_chunk_ids: list[str] | None = None,
    ) -> list[str]:
        if not chunk_scores:
            return []

        focus_terms = [str(term).lower() for term in analysis.focus_entities]
        reranked: list[tuple[str, float]] = []
        anchor_chunk_counts: Counter[str] = Counter()
        for item in anchor_items:
            for chunk_id in item.get("anchor_chunk_ids", []) or []:
                cid = str(chunk_id).strip()
                if cid:
                    anchor_chunk_counts[cid] += 1

        candidate_ids = candidate_chunk_ids or list(chunk_scores.keys())
        for chunk_id in candidate_ids:
            base_score = float(chunk_scores.get(chunk_id, 0.0))
            if base_score <= 0 and not entity_chunk_hits.get(chunk_id) and not relation_chunk_hits.get(chunk_id):
                continue
            chunk = self.chunks.get(chunk_id)
            if not chunk:
                continue
            chunk_text = self._chunk_text(chunk_id)
            lexical_score = self._lexical_overlap_score(chunk_text, query_terms)
            focus_score = sum(1 for term in focus_terms if term and term in chunk_text.lower()) * 0.25
            entity_hit_score = entity_chunk_hits.get(chunk_id, 0) * (0.22 if analysis.question_type == "procedure" else 0.18)
            relation_hit_score = relation_chunk_hits.get(chunk_id, 0) * (0.38 if analysis.question_type == "procedure" else 0.32)
            anchor_score = anchor_chunk_counts.get(chunk_id, 0) * 0.35
            structure_score = 0.0
            if analysis.question_type == "procedure" and re.search(r"(^|\n)\s*(\d+[.)]|[-*])", chunk.get("text", "")):
                structure_score += 0.12
            heading_score = self._lexical_overlap_score(_chunk_section_path(chunk), query_terms) * 0.4
            reranked.append(
                (
                    chunk_id,
                    base_score
                    + lexical_score * 1.15
                    + focus_score
                    + entity_hit_score
                    + relation_hit_score
                    + anchor_score
                    + heading_score
                    + structure_score,
                )
            )

        reranked.sort(key=lambda item: item[1], reverse=True)
        selected = [chunk_id for chunk_id, _ in reranked[:limit]]
        return self._order_chunk_ids_for_context(selected)

    def _to_csv(self, headers: list[str], rows: list[dict[str, Any]]) -> str:
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            cleaned = {}
            for key in headers:
                value = row.get(key, "")
                if isinstance(value, list):
                    cleaned[key] = ", ".join(str(item) for item in value)
                else:
                    cleaned[key] = value
            writer.writerow(cleaned)
        return output.getvalue()

class GraphLocalRetriever:
    def __init__(
        self,
        *,
        chunks_path: str,
        extracted_path: str,
        api_key: str | None,
        workspace: str = "qa_c172s_v1",
        chat_model: str = "glm-5",
        embedding_model: str = "bge-m3",
        chat_provider: str = "zhipu",
        embedding_provider: str | None = None,
        ollama_base_url: str | None = None,
        faiss_store_dir: str | None = None,
        neo4j_uri: str | None = None,
        neo4j_username: str | None = None,
        neo4j_password: str | None = None,
    ) -> None:
        self.engine = POHQueryEngine(
            chunks_path=chunks_path,
            extracted_path=extracted_path,
            api_key=api_key,
            workspace=workspace,
            chat_model=chat_model,
            embedding_model=embedding_model,
            chat_provider=chat_provider,
            embedding_provider=embedding_provider,
            ollama_base_url=ollama_base_url,
            faiss_store_dir=faiss_store_dir,
            neo4j_uri=neo4j_uri,
            neo4j_username=neo4j_username,
            neo4j_password=neo4j_password,
        )

    def research(self, question: str, top_k: int = 5) -> AnswerResult:
        return self.engine.graph_local_research(question, top_k=top_k)

    def close(self) -> None:
        self.engine.close()
