from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from knowledge_generation import (
    collect_entity_vector_records,
    extracted_entities,
    extracted_relationships,
    entity_description as shared_entity_description,
    entity_name as shared_entity_name,
    entity_type as shared_entity_type,
    record_original_chunk_ids as shared_record_original_chunk_ids,
    relationship_description as shared_relationship_description,
    relationship_keywords as shared_relationship_keywords,
    relationship_source as shared_relationship_source,
    relationship_target as shared_relationship_target,
)
from knowledge_retrieval import FaissIndexBuilder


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


def normalize_rel_type(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", value.strip().upper())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "RELATED_TO"

def workspace_fulltext_index_name(workspace: str) -> str:
    return "entity_name_fulltext_idx"


def entity_type_graph_label(entity_type: str) -> str:
    normalized = re.sub(
        r"[^\w\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+",
        "_",
        str(entity_type or "").strip(),
    ).strip("_")
    if not normalized:
        normalized = "other"
    if not re.match(r"[A-Za-z_\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", normalized[0]):
        normalized = f"type_{normalized}"
    return normalized


def _schema_name_token(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_]+", "_", str(value or "").strip())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    if normalized:
        return normalized.lower()
    return hashlib.sha1(str(value or "").encode("utf-8")).hexdigest()[:12]


ENTITY_TYPE_LABELS = tuple(
    entity_type_graph_label(value)
    for value in (
        "程序名称实体",
        "条件实体",
        "步骤实体",
        "other",
    )
)
ENTITY_TYPE_LABEL_PATTERN = "|".join(f"`{label}`" for label in ENTITY_TYPE_LABELS)


def is_internal_graph_id(value: str) -> bool:
    stripped = value.strip()
    return bool(re.match(r".+-chunk-\d{4}(?:-step-\d{2})?$", stripped))


def _infer_relationship_type(rel: dict[str, Any]) -> str:
    explicit = str(
        rel.get("type") or rel.get("relationship_type") or rel.get("keyword") or ""
    ).strip()
    if explicit:
        return explicit
    context = " ".join(
        [
            shared_relationship_source(rel),
            shared_relationship_target(rel),
            str(rel.get("description", "")).strip(),
            ", ".join(shared_relationship_keywords(rel)),
        ]
    ).lower()
    if any(token in context for token in ["next", "sequence", "步骤顺序", "下一步"]):
        return "NEXT_STEP"
    if any(token in context for token in ["set", "setting", "置于", "设置", "打开", "关闭", "状态"]):
        return "SET_TO"
    if any(token in context for token in ["condition", "precondition", "when", "场景", "条件", "适用", "前提"]):
        return "APPLIES_WHEN"
    if any(token in context for token in ["warning", "warn", "caution", "risk", "警告", "注意", "风险"]):
        return "WARNS_ABOUT"
    if any(token in context for token in ["limit", "minimum", "maximum", "禁止", "不得", "限制", "最大", "最小"]):
        return "LIMITED_TO"
    if any(token in context for token in ["part", "include", "component", "组成", "属于", "包含"]):
        return "PART_OF"
    if any(token in context for token in ["used_for", "function", "purpose", "用于", "功能", "作用"]):
        return "USED_FOR"
    if any(token in context for token in ["cause", "result", "lead", "导致", "引起", "造成"]):
        return "CAUSES"
    if any(token in context for token in ["kias", "ktas", "rpm", "磅", "英尺", "度", "value", "参数值", "速度"]):
        return "HAS_VALUE"
    return "RELATED_TO"


GENERIC_PARAMETER_ENTITY_NAMES = {
    "参数值",
    "速度参数",
    "重量参数",
    "角度参数",
    "高度参数",
}


def should_skip_parameter_entity(entity: dict[str, Any], route_type: str | None) -> bool:
    parameter_classes = {
        "parameter",
        "procedure_parameter",
        "performance_table_chart",
        "weight_balance_configuration",
    }
    values = {
        str(route_type or "").strip().lower(),
        str(entity.get("template_type") or "").strip().lower(),
    }
    if not any(value in parameter_classes for value in values):
        return False
    return shared_entity_name(entity) in GENERIC_PARAMETER_ENTITY_NAMES


def payload_chunk_id(payload: dict[str, Any]) -> str:
    candidate_ids: list[str] = []
    for key in ("entities", "relationships", "relations"):
        items = payload.get(key, [])
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            candidate_ids.extend(shared_record_original_chunk_ids(item))
    unique_ids: list[str] = []
    seen: set[str] = set()
    for value in candidate_ids:
        chunk_id = str(value or "").strip()
        if not chunk_id or chunk_id in seen:
            continue
        seen.add(chunk_id)
        unique_ids.append(chunk_id)
    return unique_ids[0] if unique_ids else ""


def _record_chunk_ids(record: dict[str, Any], fallback_chunk_id: str = "") -> list[str]:
    values = record.get("original_chunk_ids", [])
    if isinstance(values, list):
        items = [str(item).strip() for item in values if str(item).strip()]
    elif isinstance(values, str) and values.strip():
        items = [values.strip()]
    else:
        items = []

    single = str(record.get("original_chunk_id", "")).strip()
    if single and single not in items:
        items.append(single)

    for key in ("source_chunk_id", "source_id", "chunk_id"):
        value = str(record.get(key, "")).strip()
        if value and value not in items:
            items.append(value)

    fallback = str(fallback_chunk_id or "").strip()
    if fallback and fallback not in items:
        items.append(fallback)

    return items


@dataclass(slots=True)
class Neo4jImportResult:
    workspace: str
    chunk_count: int
    result_count: int
    entity_count: int
    relationship_count: int


class Neo4jPOHBuilder:
    def __init__(
        self,
        uri: str,
        username: str,
        password: str,
        workspace: str = "qa_c172s_v1",
    ) -> None:
        from neo4j import GraphDatabase

        uri = _strip_wrapping_quotes(uri)
        username = _strip_wrapping_quotes(username)
        password = _strip_wrapping_quotes(password)
        self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self.workspace = workspace

    def close(self) -> None:
        self.driver.close()

    def build_from_files(self, chunks_path: str, extracted_path: str) -> Neo4jImportResult:
        chunks = json.loads(Path(chunks_path).read_text(encoding="utf-8"))
        extracted = json.loads(Path(extracted_path).read_text(encoding="utf-8"))
        if isinstance(extracted, dict):
            raw_results = extracted.get("results", [])
        elif isinstance(extracted, list):
            raw_results = extracted
        else:
            raw_results = []
        results: list[dict[str, Any]] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            if "payload" in item:
                results.append(item)
                continue
            results.append(
                {
                    "chunk_id": payload_chunk_id(item),
                    "payload": item,
                }
            )

        with self.driver.session() as session:
            self._ensure_constraints(session)
            for result in results:
                self._merge_extraction_result(session, result)

        return Neo4jImportResult(
            workspace=self.workspace,
            chunk_count=len(chunks),
            result_count=len(results),
            entity_count=len(extracted_entities(extracted)),
            relationship_count=len(extracted_relationships(extracted)),
        )

    def _ensure_constraints(self, session) -> None:
        for label in ENTITY_TYPE_LABELS:
            constraint_name = f"entity_name_unique_{_schema_name_token(label)}"
            session.run(
                f"CREATE CONSTRAINT {constraint_name} IF NOT EXISTS "
                f"FOR (n:`{label}`) REQUIRE n.entity_name IS UNIQUE"
            ).consume()
        self._ensure_fulltext_index(session)

    def _ensure_fulltext_index(self, session) -> None:
        index_name = workspace_fulltext_index_name(self.workspace)
        try:
            session.run(
                f"""
                CREATE FULLTEXT INDEX {index_name} IF NOT EXISTS
                FOR (n:{ENTITY_TYPE_LABEL_PATTERN})
                ON EACH [n.entity_name]
                OPTIONS {{
                    indexConfig: {{
                        `fulltext.analyzer`: 'cjk',
                        `fulltext.eventually_consistent`: true
                    }}
                }}
                """
            ).consume()
            return
        except Exception:
            pass

        try:
            session.run(
                f"""
                CREATE FULLTEXT INDEX {index_name} IF NOT EXISTS
                FOR (n:{ENTITY_TYPE_LABEL_PATTERN})
                ON EACH [n.entity_name]
                """
            ).consume()
        except Exception:
            return

    def _merge_extraction_result(self, session, result: dict[str, Any]) -> None:
        chunk_id = result["chunk_id"]
        payload = result.get("payload", {})
        route_type = result.get("route_type")
        if route_type in (None, "") and isinstance(payload, dict):
            route_type = payload.get("route_type")
        if any(
            key in result
            for key in ("procedural_results", "parameter_results", "descriptive_results")
        ):
            domain_payloads = [
                result.get("procedural_results", {}),
                result.get("parameter_results", {}),
                result.get("descriptive_results", {}),
            ]
            for domain_payload in domain_payloads:
                entity_type_lookup = {
                    shared_entity_name(entity): shared_entity_type(entity, default="other")
                    for entity in domain_payload.get("entities", [])
                    if isinstance(entity, dict) and shared_entity_name(entity)
                }
                for entity in domain_payload.get("entities", []):
                    self._merge_entity(session, entity, chunk_id, route_type)
                for rel in domain_payload.get("relationships", []):
                    self._merge_relationship(session, rel, chunk_id, entity_type_lookup)
            return

        entities = result.get("entities")
        if not isinstance(entities, list) and isinstance(payload, dict):
            entities = payload.get("entities", [])
        relationships = result.get("relationships")
        if not isinstance(relationships, list) and isinstance(payload, dict):
            relationships = payload.get("relationships", payload.get("relations", []))

        entity_type_lookup = {
            shared_entity_name(entity): shared_entity_type(entity, default="other")
            for entity in entities if isinstance(entity, dict) and shared_entity_name(entity)
        }
        for entity in entities if isinstance(entities, list) else []:
            self._merge_entity(session, entity, chunk_id, route_type)
        for rel in relationships if isinstance(relationships, list) else []:
            self._merge_relationship(session, rel, chunk_id, entity_type_lookup)

    def _merge_entity(
        self,
        session,
        entity: dict[str, Any],
        chunk_id: str,
        route_type: str | None,
    ) -> None:
        entity_id = shared_entity_name(entity)
        if (
            not entity_id
            or is_internal_graph_id(entity_id)
            or should_skip_parameter_entity(entity, route_type)
        ):
            return
        entity_kind = shared_entity_type(entity, default="other")
        entity_label = entity_type_graph_label(entity_kind)
        original_chunk_ids = _record_chunk_ids(entity, chunk_id)
        session.run(
            f"""
            MERGE (e {{entity_name: $entity_name, entity_type: $entity_type}})
            REMOVE e:`{ENTITY_TYPE_LABELS[0]}`:`{ENTITY_TYPE_LABELS[1]}`:`{ENTITY_TYPE_LABELS[2]}`:`{ENTITY_TYPE_LABELS[3]}`
            SET e:`{entity_label}`
            SET
                e.entity_type = $entity_type,
                e.original_chunk_ids = reduce(
                    acc = [],
                    item IN coalesce(e.original_chunk_ids, []) + $original_chunk_ids |
                    CASE
                        WHEN item IS NULL OR trim(toString(item)) = "" OR item IN acc THEN acc
                        ELSE acc + item
                    END
                ),
                e.description =
                CASE
                    WHEN trim(coalesce(e.description, "")) = "" THEN $description
                    WHEN trim(coalesce($description, "")) = "" THEN e.description
                    WHEN e.description CONTAINS $description THEN e.description
                    WHEN $description CONTAINS e.description THEN $description
                    ELSE e.description + " | " + $description
                END
            REMOVE e.workspace,
                   e.entity_id,
                   e.type,
                   e.name,
                   e.aliases,
                   e.display_type,
                   e.parameter_role,
                   e.step_id,
                   e.step_index,
                   e.step_text,
                   e.step_label,
                   e.scenario,
                   e.precondition,
                   e.target_object,
                   e.expected_state,
                   e.condition_text,
                   e.section_path,
                   e.route_type,
                   e.template_type,
                   e.knowledge_class,
                   e.visual_group,
                   e.color,
                   e.original_chunk_id,
                   e.primary_chunk_id
            """,
            entity_name=entity_id,
            entity_type=entity_kind,
            description=shared_entity_description(entity),
            original_chunk_ids=original_chunk_ids,
        ).consume()

    def _merge_relationship(
        self,
        session,
        relationship: dict[str, Any],
        chunk_id: str,
        entity_type_lookup: dict[str, str],
    ) -> None:
        source = shared_relationship_source(relationship)
        target = shared_relationship_target(relationship)
        if not source or not target or is_internal_graph_id(source) or is_internal_graph_id(target):
            return
        source_type = str(entity_type_lookup.get(source, "")).strip()
        target_type = str(entity_type_lookup.get(target, "")).strip()
        if not source_type or not target_type:
            return
        source_label = entity_type_graph_label(source_type)
        target_label = entity_type_graph_label(target_type)
        rel_type = normalize_rel_type(_infer_relationship_type(relationship))
        original_chunk_ids = _record_chunk_ids(relationship, chunk_id)
        session.run(
            f"""
            MERGE (s {{entity_name: $source, entity_type: $source_type}})
            SET s:`{source_label}`
            MERGE (t {{entity_name: $target, entity_type: $target_type}})
            SET t:`{target_label}`
            MERGE (s)-[r:{rel_type}]->(t)
            SET r.keyword = $keyword,
                r.description =
                CASE
                    WHEN trim(coalesce(r.description, "")) = "" THEN $description
                    WHEN trim(coalesce($description, "")) = "" THEN r.description
                    WHEN r.description CONTAINS $description THEN r.description
                    WHEN $description CONTAINS r.description THEN $description
                    ELSE r.description
                END,
                r.original_chunk_ids = reduce(
                    acc = [],
                    item IN coalesce(r.original_chunk_ids, []) + $original_chunk_ids |
                    CASE
                        WHEN item IS NULL OR trim(toString(item)) = "" OR item IN acc THEN acc
                        ELSE acc + item
                    END
                )
            REMOVE r.relation_key,
                   r.keywords,
                   r.original_chunk_id,
                   r.source_chunk_id,
                   r.evidence_chunk_id,
                   r.chunk_id,
                   r.route_type,
                   r.template_type,
                   r.knowledge_class,
                   r.visual_group,
                   r.color
            """,
            source=source,
            target=target,
            source_type=source_type,
            target_type=target_type,
            keyword=str(rel_type).strip().lower(),
            description=shared_relationship_description(relationship),
            original_chunk_ids=original_chunk_ids,
        ).consume()

    def clear_workspace(self) -> int:
        with self.driver.session() as session:
            record = session.run(
                """
                MATCH (n)
                WITH collect(n) AS nodes
                UNWIND nodes AS n
                DETACH DELETE n
                RETURN count(n) AS removed_count
                """
            ).single()
        return int(record["removed_count"]) if record else 0


@dataclass(slots=True)
class KnowledgeStorageResult:
    entity_faiss_dir: str
    entity_count: int
    neo4j_status: str


class KnowledgeStorageManager:
    def __init__(
        self,
        *,
        api_key: str | None,
        chat_model: str,
        embedding_model: str,
        chat_provider: str = "zhipu",
        embedding_provider: str | None = None,
        ollama_base_url: str = "http://localhost:11434",
        neo4j_uri: str | None = None,
        neo4j_username: str | None = None,
        neo4j_password: str | None = None,
        workspace: str = "qa_c172s_v1",
    ) -> None:
        self.api_key = api_key
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.chat_provider = chat_provider
        self.embedding_provider = embedding_provider
        self.ollama_base_url = ollama_base_url
        self.neo4j_uri = neo4j_uri
        self.neo4j_username = neo4j_username
        self.neo4j_password = neo4j_password
        self.workspace = workspace

    def store(
        self,
        *,
        chunks_path: str,
        extracted_path: str,
        output_dir: str,
    ) -> KnowledgeStorageResult:
        output_root = Path(output_dir).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        entity_root = output_root

        extracted = json.loads(Path(extracted_path).expanduser().resolve().read_text(encoding="utf-8"))
        entity_records = collect_entity_vector_records(extracted)

        neo4j_status = "未启用 Neo4j"
        should_sync_neo4j = bool(self.neo4j_uri and self.neo4j_username and self.neo4j_password)

        def write_entity_vectors() -> None:
            faiss_builder = FaissIndexBuilder(
                api_key=self.api_key,
                embedding_model=self.embedding_model,
                chat_model=self.chat_model,
                chat_provider=self.chat_provider,
                embedding_provider=self.embedding_provider,
                ollama_base_url=self.ollama_base_url,
            )
            faiss_builder.write_vector_records(entity_records, str(entity_root))

        def sync_neo4j_graph() -> str:
            if not should_sync_neo4j:
                return "未启用 Neo4j"
            builder = Neo4jPOHBuilder(
                uri=self.neo4j_uri or "",
                username=self.neo4j_username or "",
                password=self.neo4j_password or "",
                workspace=self.workspace,
            )
            try:
                builder.build_from_files(chunks_path, extracted_path)
            finally:
                builder.close()
            return f"已同步 Neo4j: {self.neo4j_uri}"

        if should_sync_neo4j:
            with ThreadPoolExecutor(max_workers=2) as executor:
                vector_future = executor.submit(write_entity_vectors)
                graph_future = executor.submit(sync_neo4j_graph)
                vector_future.result()
                neo4j_status = graph_future.result()
        else:
            write_entity_vectors()

        return KnowledgeStorageResult(
            entity_faiss_dir=str(output_root),
            entity_count=len(entity_records),
            neo4j_status=neo4j_status,
        )
