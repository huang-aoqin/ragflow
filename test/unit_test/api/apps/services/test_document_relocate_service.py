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
"""Unit tests for document relocate without re-parsing."""

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.p2


def _stub(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    if "." in name:
        parent_name, _, child_name = name.rpartition(".")
        parent_mod = sys.modules.get(parent_name)
        if parent_mod is not None:
            monkeypatch.setattr(parent_mod, child_name, mod, raising=False)
    return mod


@contextmanager
def _connection_context():
    yield


def _load_relocate_module(monkeypatch, *, storage, store, query_docs=None, moved_doc=None):
    query_docs = query_docs if query_docs is not None else []
    moved_doc = moved_doc or SimpleNamespace(to_dict=lambda: {"id": "doc-1", "kb_id": "dstKb"})

    _stub(monkeypatch, "api")
    _stub(monkeypatch, "api.db")
    _stub(
        monkeypatch,
        "api.db.db_models",
        DB=SimpleNamespace(connection_context=_connection_context, atomic=_connection_context),
        Document=MagicMock(),
        Knowledgebase=MagicMock(),
    )
    _stub(monkeypatch, "api.db.services")
    _stub(monkeypatch, "api.db.services.doc_metadata_service", DocMetadataService=SimpleNamespace(_get_doc_meta_index_name=lambda tenant_id: f"ragflow_doc_meta_{tenant_id}"))
    _stub(
        monkeypatch,
        "api.db.services.document_service",
        DocumentService=SimpleNamespace(
            query=lambda **kwargs: query_docs,
            get_by_id=lambda doc_id: (True, moved_doc),
        ),
    )
    _stub(
        monkeypatch,
        "api.db.services.file2document_service",
        File2DocumentService=SimpleNamespace(get_by_document_id=lambda doc_id: []),
    )
    _stub(
        monkeypatch,
        "api.db.services.file_service",
        FileService=SimpleNamespace(),
    )
    _stub(monkeypatch, "common")
    _stub(monkeypatch, "common.settings", STORAGE_IMPL=storage, docStoreConn=store)
    _stub(
        monkeypatch,
        "common.constants",
        FileSource=SimpleNamespace(KNOWLEDGEBASE="knowledgebase"),
        TaskStatus=SimpleNamespace(RUNNING=SimpleNamespace(value="1")),
    )
    _stub(monkeypatch, "common.doc_store")
    _stub(monkeypatch, "common.doc_store.doc_store_base", OrderByExpr=lambda: None)
    _stub(
        monkeypatch,
        "common.time_utils",
        current_timestamp=lambda: 1,
        datetime_format=lambda value: "now",
    )
    _stub(monkeypatch, "rag")
    _stub(monkeypatch, "rag.nlp")
    _stub(monkeypatch, "rag.nlp.search", index_name=lambda tenant_id: f"ragflow_{tenant_id}")
    _stub(monkeypatch, "rag.utils")
    _stub(
        monkeypatch,
        "rag.utils.base64_image",
        parse_storage_composite_id=lambda composite_id: tuple(composite_id.split("-", 1)) if composite_id and "-" in composite_id else None,
    )

    module_path = Path(__file__).resolve().parents[5] / "api" / "apps" / "services" / "document_relocate_service.py"
    spec = importlib.util.spec_from_file_location("test_document_relocate_service_module", module_path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "test_document_relocate_service_module", module)
    spec.loader.exec_module(module)
    return module


def _doc(**kwargs):
    data = {
        "id": "doc-1",
        "kb_id": "kbsrc",
        "name": "a.pdf",
        "location": "a.pdf",
        "thumbnail": "",
        "chunk_num": 1,
        "token_num": 8,
        "run": "3",
        "progress": 1.0,
    }
    data.update(kwargs)
    return SimpleNamespace(**data, to_dict=lambda: data)


def _kb(**kwargs):
    data = {"id": "kbsrc", "tenant_id": "tenant-1", "embd_id": "embd-a", "name": "src"}
    data.update(kwargs)
    return SimpleNamespace(**data)


def test_rewrite_kb_id_keeps_list_shape(monkeypatch):
    module = _load_relocate_module(monkeypatch, storage=MagicMock(), store=MagicMock())
    assert module._rewrite_kb_id(["srcKb"], "dstKb") == ["dstKb"]
    assert module._rewrite_kb_id("srcKb", "dstKb") == "dstKb"


def test_assert_relocatable_rejects_parsing_and_embedding_mismatch(monkeypatch):
    module = _load_relocate_module(monkeypatch, storage=MagicMock(), store=MagicMock())
    source = _kb()
    target = _kb(id="dstKb", name="dst")
    with pytest.raises(module.DocumentRelocateError, match="parsing"):
        module._assert_relocatable(_doc(run="1"), source, target)
    with pytest.raises(module.DocumentRelocateError, match="parsing"):
        module._assert_relocatable(_doc(progress=0.4), source, target)
    with pytest.raises(module.DocumentRelocateError, match="embedding"):
        module._assert_relocatable(_doc(), source, _kb(id="dstKb", embd_id="embd-b"))


def test_relocate_document_same_dataset_is_noop(monkeypatch):
    module = _load_relocate_module(monkeypatch, storage=MagicMock(), store=MagicMock())
    document = _doc()
    kb = _kb()
    assert module.relocate_document(document, kb, kb, "tenant-1")["id"] == "doc-1"


def test_relocate_document_copies_objects_and_rewrites_chunk(monkeypatch):
    storage = MagicMock()
    storage.obj_exist.side_effect = lambda bucket, name: bucket == "kbsrc"
    storage.copy.return_value = True
    store = MagicMock()
    store.search.return_value = {"hits": {"hits": []}}
    store.get_doc_ids.return_value = ["chunk-1"]
    store.get_fields.return_value = {"chunk-1": {"img_id": "kbsrc-chunk-1", "kb_id": "kbsrc"}}
    store.update.return_value = True
    store.index_exist.return_value = False
    module = _load_relocate_module(monkeypatch, storage=storage, store=store)
    monkeypatch.setattr(module, "_update_document_ownership", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_adjust_knowledgebase_stats", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_move_linked_files", lambda *args, **kwargs: None)

    result = module.relocate_document(_doc(), _kb(), _kb(id="dstKb", name="dst"), "tenant-1")

    assert result["kb_id"] == "dstKb"
    storage.copy.assert_any_call("kbsrc", "a.pdf", "dstKb", "a.pdf")
    storage.copy.assert_any_call("kbsrc", "chunk-1", "dstKb", "chunk-1")
    store.update.assert_called()
    update_fields = store.update.call_args[0][1]
    assert update_fields["kb_id"] == "dstKb"
    assert update_fields["img_id"] == "dstKb-chunk-1"
    storage.rm.assert_any_call("kbsrc", "a.pdf")
