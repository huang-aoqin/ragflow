#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

from api.db.db_models import DB, Document, Knowledgebase
from api.db.services.doc_metadata_service import DocMetadataService
from api.db.services.document_service import DocumentService
from api.db.services.file2document_service import File2DocumentService
from api.db.services.file_service import FileService
from common import settings
from common.constants import FileSource, TaskStatus
from common.doc_store.doc_store_base import OrderByExpr
from common.time_utils import current_timestamp, datetime_format
from rag.nlp import search


class DocumentRelocateError(ValueError):
    pass


def relocate_document(document, source_kb, target_kb, tenant_id: str) -> dict:
    """Move a parsed document to another dataset without re-parsing.

    Keeps the document id, copies storage objects into the target dataset
    bucket, rewrites chunk ``kb_id`` / ``img_id``, and updates dataset stats.
    """
    source_kb_id = source_kb.id
    target_kb_id = target_kb.id
    if source_kb_id == target_kb_id:
        return document.to_dict() if hasattr(document, "to_dict") else dict(document)

    with DB.connection_context():
        return _relocate_document(document, source_kb, target_kb, tenant_id)


def _relocate_document(document, source_kb, target_kb, tenant_id: str) -> dict:
    source_kb_id = source_kb.id
    target_kb_id = target_kb.id
    _assert_relocatable(document, source_kb, target_kb)

    source_location = document.location or document.name
    if not source_location:
        raise DocumentRelocateError("Document storage location is missing.")
    if not settings.STORAGE_IMPL.obj_exist(source_kb_id, source_location):
        raise DocumentRelocateError("Source document object does not exist.")

    target_location = _resolve_target_location(document.id, target_kb_id, source_location)
    copied: list[tuple[str, str, str, str]] = []
    rewritten: list[tuple[str, object, str | None]] = []
    document_updated = False
    stats_updated = False
    files_moved: list[tuple[str, str, str | None]] = []
    chunk_num = int(document.chunk_num or 0)
    token_num = int(document.token_num or 0)

    try:
        _copy_object(source_kb_id, source_location, target_kb_id, target_location, copied)
        _copy_thumbnail(document, source_kb_id, target_kb_id, copied)
        _copy_chunk_images_and_rewrite_es(document, source_kb_id, target_kb_id, tenant_id, copied, rewritten)
        _update_document_ownership(document.id, source_kb_id, target_kb_id, target_location)
        document_updated = True
        _adjust_knowledgebase_stats(source_kb_id, target_kb_id, chunk_num, token_num)
        stats_updated = True
        _move_linked_files(document.id, target_kb, tenant_id, target_location, files_moved)
        _rewrite_document_metadata(document.id, source_kb_id, target_kb_id, tenant_id)
    except Exception:
        _rollback(
            document.id,
            source_kb_id,
            target_kb_id,
            source_location,
            document_updated,
            stats_updated,
            chunk_num,
            token_num,
            rewritten,
            copied,
            files_moved,
            tenant_id,
        )
        raise

    _remove_copied_sources(copied)
    ok, moved = DocumentService.get_by_id(document.id)
    if not ok:
        raise DocumentRelocateError("Document disappeared after relocate.")
    return moved.to_dict()


def _assert_relocatable(document, source_kb, target_kb) -> None:
    if str(document.run) == TaskStatus.RUNNING.value:
        raise DocumentRelocateError("Document is parsing and cannot be relocated.")
    progress = float(document.progress or 0)
    if 0 < progress < 1:
        raise DocumentRelocateError("Document is parsing and cannot be relocated.")
    if (source_kb.embd_id or "") != (target_kb.embd_id or ""):
        raise DocumentRelocateError("Source and target datasets use different embedding models.")
    if source_kb.tenant_id != target_kb.tenant_id:
        raise DocumentRelocateError("Source and target datasets belong to different tenants.")
    occupied = DocumentService.query(kb_id=target_kb.id, name=document.name)
    if any(row.id != document.id for row in occupied):
        raise DocumentRelocateError("Target dataset already has a document with this name.")


def _resolve_target_location(document_id: str, target_kb_id: str, source_location: str) -> str:
    occupied = DocumentService.query(kb_id=target_kb_id, location=source_location)
    occupied = [row for row in occupied if row.id != document_id]
    object_taken = settings.STORAGE_IMPL.obj_exist(target_kb_id, source_location)
    if not occupied and not object_taken:
        return source_location
    return f"{document_id}_{source_location}"


def _copy_object(source_bucket: str, source_object: str, target_bucket: str, target_object: str, copied: list) -> None:
    if not settings.STORAGE_IMPL.copy(source_bucket, source_object, target_bucket, target_object):
        raise DocumentRelocateError(f"Failed to copy object {source_bucket}/{source_object}.")
    copied.append((source_bucket, source_object, target_bucket, target_object))


def _copy_thumbnail(document, source_kb_id: str, target_kb_id: str, copied: list) -> None:
    thumbnail = document.thumbnail or ""
    if not thumbnail or thumbnail.startswith("data:") or len(thumbnail) > 255 or "base64" in thumbnail:
        return
    if settings.STORAGE_IMPL.obj_exist(source_kb_id, thumbnail):
        _copy_object(source_kb_id, thumbnail, target_kb_id, thumbnail, copied)


def _list_document_chunks(document, tenant_id: str, kb_id: str) -> list[dict]:
    page = 0
    page_size = 1000
    chunks: list[dict] = []
    while True:
        result = settings.docStoreConn.search(
            ["img_id", "kb_id"],
            [],
            {"doc_id": document.id},
            [],
            OrderByExpr(),
            page * page_size,
            page_size,
            search.index_name(tenant_id),
            [kb_id],
        )
        chunk_ids = settings.docStoreConn.get_doc_ids(result)
        if not chunk_ids:
            break
        fields = settings.docStoreConn.get_fields(result, ["img_id", "kb_id"])
        for chunk_id in chunk_ids:
            item = fields.get(chunk_id, {})
            chunks.append({"id": chunk_id, "img_id": item.get("img_id") or "", "kb_id": item.get("kb_id")})
        if len(chunk_ids) < page_size:
            break
        page += 1
    return chunks


def _copy_chunk_images_and_rewrite_es(
    document,
    source_kb_id: str,
    target_kb_id: str,
    tenant_id: str,
    copied: list,
    rewritten: list,
) -> None:
    chunks = _list_document_chunks(document, tenant_id, source_kb_id)
    chunk_num = int(document.chunk_num or 0)
    if chunk_num > 0 and not chunks:
        raise DocumentRelocateError("Document chunks were not found in the doc store.")
    copied_images: set[str] = set()
    index_name = search.index_name(tenant_id)
    for chunk in chunks:
        image_id = chunk.get("img_id") or ""
        new_image_id = image_id
        image_object = _chunk_image_object(image_id, source_kb_id)
        if image_object:
            if image_object not in copied_images and settings.STORAGE_IMPL.obj_exist(source_kb_id, image_object):
                _copy_object(source_kb_id, image_object, target_kb_id, image_object, copied)
                copied_images.add(image_object)
            new_image_id = f"{target_kb_id}-{image_object}"
        update_fields = {"kb_id": _rewrite_kb_id(chunk.get("kb_id"), target_kb_id)}
        if new_image_id != image_id:
            update_fields["img_id"] = new_image_id
        if not settings.docStoreConn.update({"id": chunk["id"]}, update_fields, index_name, source_kb_id):
            raise DocumentRelocateError(f"Failed to update chunk {chunk['id']} dataset id.")
        rewritten.append((chunk["id"], chunk.get("kb_id"), image_id or None))


def _chunk_image_object(image_id: str, source_kb_id: str) -> str | None:
    prefix = f"{source_kb_id}-"
    if image_id.startswith(prefix) and len(image_id) > len(prefix):
        return image_id[len(prefix) :]
    return None


def _rewrite_kb_id(original, target_kb_id: str):
    if isinstance(original, list):
        return [target_kb_id]
    return target_kb_id


def _update_document_ownership(document_id: str, source_kb_id: str, target_kb_id: str, target_location: str) -> None:
    updated = (
        Document.update(
            kb_id=target_kb_id,
            location=target_location,
            update_time=current_timestamp(),
            update_date=datetime_format(datetime.now()),
        )
        .where((Document.id == document_id) & (Document.kb_id == source_kb_id))
        .execute()
    )
    if updated != 1:
        raise DocumentRelocateError("Failed to update document dataset id.")


def _adjust_knowledgebase_stats(source_kb_id: str, target_kb_id: str, chunk_num: int, token_num: int) -> None:
    with DB.atomic():
        source_updated = (
            Knowledgebase.update(
                doc_num=Knowledgebase.doc_num - 1,
                chunk_num=Knowledgebase.chunk_num - chunk_num,
                token_num=Knowledgebase.token_num - token_num,
                update_time=current_timestamp(),
                update_date=datetime_format(datetime.now()),
            )
            .where(Knowledgebase.id == source_kb_id)
            .execute()
        )
        target_updated = (
            Knowledgebase.update(
                doc_num=Knowledgebase.doc_num + 1,
                chunk_num=Knowledgebase.chunk_num + chunk_num,
                token_num=Knowledgebase.token_num + token_num,
                update_time=current_timestamp(),
                update_date=datetime_format(datetime.now()),
            )
            .where(Knowledgebase.id == target_kb_id)
            .execute()
        )
        if source_updated != 1 or target_updated != 1:
            raise DocumentRelocateError("Failed to update dataset statistics.")


def _move_linked_files(document_id: str, target_kb, tenant_id: str, target_location: str, files_moved: list) -> None:
    links = File2DocumentService.get_by_document_id(document_id)
    if not links:
        return
    root_folder = FileService.get_root_folder(tenant_id)
    FileService.init_knowledgebase_docs(root_folder["id"], tenant_id)
    kb_root_folder = FileService.get_kb_folder(tenant_id)
    kb_folder = FileService.new_a_file_from_kb(target_kb.tenant_id, target_kb.name, kb_root_folder["id"])
    target_folder_id = kb_folder["id"] if isinstance(kb_folder, dict) else kb_folder.id
    for link in links:
        ok, file = FileService.get_by_id(link.file_id)
        if not ok:
            continue
        files_moved.append((file.id, file.parent_id, file.location))
        update = {"location": target_location}
        if (file.source_type or "") == FileSource.KNOWLEDGEBASE:
            update["parent_id"] = target_folder_id
        FileService.update_by_id(file.id, update)


def _rewrite_document_metadata(document_id: str, source_kb_id: str, target_kb_id: str, tenant_id: str) -> None:
    index_name = DocMetadataService._get_doc_meta_index_name(tenant_id)
    if not settings.docStoreConn.index_exist(index_name, ""):
        return
    if not settings.docStoreConn.get(document_id, index_name, [source_kb_id]):
        return
    if not settings.docStoreConn.update({"id": document_id}, {"kb_id": target_kb_id}, index_name, source_kb_id):
        raise DocumentRelocateError("Failed to update document metadata dataset id.")


def _rollback(
    document_id: str,
    source_kb_id: str,
    target_kb_id: str,
    source_location: str,
    document_updated: bool,
    stats_updated: bool,
    chunk_num: int,
    token_num: int,
    rewritten: list,
    copied: list,
    files_moved: list,
    tenant_id: str,
) -> None:
    index_name = search.index_name(tenant_id)
    for chunk_id, original_kb, image_id in reversed(rewritten):
        fields = {"kb_id": original_kb if original_kb is not None else source_kb_id}
        if image_id is not None:
            fields["img_id"] = image_id
        try:
            settings.docStoreConn.update({"id": chunk_id}, fields, index_name, target_kb_id)
        except Exception:
            logger.exception("Failed to roll back chunk %s", chunk_id)
    if document_updated:
        try:
            Document.update(
                kb_id=source_kb_id,
                location=source_location,
                update_time=current_timestamp(),
                update_date=datetime_format(datetime.now()),
            ).where((Document.id == document_id) & (Document.kb_id == target_kb_id)).execute()
        except Exception:
            logger.exception("Failed to roll back document %s", document_id)
    if stats_updated:
        try:
            _adjust_knowledgebase_stats(target_kb_id, source_kb_id, chunk_num, token_num)
        except Exception:
            logger.exception("Failed to roll back dataset statistics for %s", document_id)
    for file_id, parent_id, location in files_moved:
        try:
            FileService.update_by_id(file_id, {"parent_id": parent_id, "location": location})
        except Exception:
            logger.exception("Failed to roll back file %s", file_id)
    try:
        _rewrite_document_metadata(document_id, target_kb_id, source_kb_id, tenant_id)
    except Exception:
        logger.exception("Failed to roll back metadata for %s", document_id)
    for _, _, target_bucket, target_object in copied:
        try:
            settings.STORAGE_IMPL.rm(target_bucket, target_object)
        except Exception:
            logger.exception("Failed to remove copied object %s/%s", target_bucket, target_object)


def _remove_copied_sources(copied: list) -> None:
    for source_bucket, source_object, _, _ in copied:
        try:
            settings.STORAGE_IMPL.rm(source_bucket, source_object)
        except Exception:
            logger.exception("Failed to remove source object %s/%s", source_bucket, source_object)
