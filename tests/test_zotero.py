import httpx

from rai.config import ZoteroSettings
from rai.zotero import NO_ATTACHMENT, Zotero, make_cite_key

ITEMS = [
    {
        "key": "AAA",
        "data": {
            "itemType": "journalArticle",
            "title": "Platform Labour",
            "creators": [
                {"creatorType": "author", "firstName": "Ana", "lastName": "Ruiz"}
            ],
            "date": "2021-03",
            "DOI": "10.1/xyz",
            "tags": [{"tag": "lit-review"}, {"tag": "core"}],
            "collections": ["C1"],
            "extra": "Citation Key: ruiz2021platform",
        },
    },
    {
        "key": "BBB",
        "data": {
            "itemType": "book",
            "title": "Work and Time",
            "creators": [{"creatorType": "author", "name": "Collective"}],
            "date": "1999",
            "tags": [{"tag": "lit-review"}],
            "collections": [],
        },
    },
]


def make_client(tmp_path, seen):
    storage = tmp_path / "Zotero" / "storage" / "ATT1"
    storage.mkdir(parents=True)
    (storage / "paper.pdf").write_bytes(b"%PDF-1.4")

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        path = request.url.path
        if path.endswith("/collections"):
            return httpx.Response(200, json=[{"key": "C1", "data": {"name": "Review"}}])
        if path.endswith("/children"):
            if "/AAA/" in path:
                return httpx.Response(
                    200,
                    json=[
                        {
                            "data": {
                                "itemType": "attachment",
                                "key": "ATT1",
                                "linkMode": "imported_file",
                                "contentType": "application/pdf",
                                "filename": "paper.pdf",
                            }
                        }
                    ],
                )
            return httpx.Response(200, json=[])
        if path.endswith("/items/top"):
            tags = request.url.params.get_list("tag")
            items = ITEMS
            if "collections/C1" in path:
                items = [i for i in items if "C1" in i["data"]["collections"]]
            if tags == ["lit-review || core"] or not tags:
                pass
            elif tags == ["lit-review", "core"]:
                items = [i for i in items if len(i["data"]["tags"]) == 2]
            return httpx.Response(200, json=items)
        return httpx.Response(404)

    settings = ZoteroSettings(data_dir=str(tmp_path / "Zotero"))
    z = Zotero(settings)
    z.client = httpx.Client(transport=httpx.MockTransport(handler))
    return z


def test_tag_any_and_all(tmp_path):
    seen = []
    z = make_client(tmp_path, seen)
    any_items = z.items(tags=["lit-review", "core"], tag_match="any")
    assert {i.key for i in any_items} == {"AAA", "BBB"}
    assert any("lit-review+%7C%7C+core" in str(u) or "%7C%7C" in str(u) for u in seen)
    all_items = z.items(tags=["lit-review", "core"], tag_match="all")
    assert [i.key for i in all_items] == ["AAA"]


def test_collection_scope_files_and_keys(tmp_path):
    z = make_client(tmp_path, [])
    items = z.items(collection="Review")
    assert [i.key for i in items] == ["AAA"]
    item = items[0]
    assert item.cite_key == "ruiz2021platform"
    assert item.file and item.file.name == "paper.pdf"
    assert item.year == "2021" and item.authors == ["Ana Ruiz"]


def test_fallback_cite_key():
    key = make_cite_key(ITEMS[1]["data"], "1999")
    assert key == "collective1999work"


def test_key_sources(tmp_path):
    native = {**ITEMS[0], "data": {**ITEMS[0]["data"], "citationKey": "ruizNative"}}
    assert Zotero._to_item(native).key_source == "zotero"
    assert Zotero._to_item(native).cite_key == "ruizNative"
    assert Zotero._to_item(ITEMS[0]).key_source == "extra"
    assert Zotero._to_item(ITEMS[1]).key_source == "generated"
    placeholder = {
        **ITEMS[0],
        "data": {**ITEMS[0]["data"], "citationKey": "zotero-item-7"},
    }
    assert Zotero._to_item(placeholder).key_source == "placeholder"
    legacy_placeholder = {
        **ITEMS[0],
        "data": {
            **ITEMS[0]["data"],
            "citationKey": "",
            "extra": "Citation Key: item-7",
        },
    }
    assert Zotero._to_item(legacy_placeholder).key_source == "placeholder"


def test_isbns_are_normalised_from_the_zotero_field():
    item = Zotero._to_item(
        {
            **ITEMS[0],
            "data": {
                **ITEMS[0]["data"],
                "ISBN": "978-0-9728196-4-0 0306406152",
            },
        }
    )
    assert item.isbns == ["9780972819640", "9780306406157"]


def test_annotations_come_from_the_attachment_and_notes_from_the_item(tmp_path):
    seen = []
    z = make_client(tmp_path, seen)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/ATT1/children"):
            return httpx.Response(
                200,
                json=[
                    {
                        "key": "AN1",
                        "data": {
                            "itemType": "annotation",
                            "annotationType": "highlight",
                            "annotationText": "flexibility is largely illusory",
                            "annotationComment": "my doubt",
                            "annotationPageLabel": "47",
                        },
                    }
                ],
            )
        if path.endswith("/AAA/children"):
            return httpx.Response(
                200,
                json=[
                    {
                        "key": "ATT1",
                        "data": {
                            "itemType": "attachment",
                            "key": "ATT1",
                            "linkMode": "imported_file",
                            "contentType": "application/pdf",
                            "filename": "paper.pdf",
                        },
                    },
                    {"key": "NOTE1", "data": {"itemType": "note", "note": "<p>Hi</p>"}},
                ],
            )
        return httpx.Response(200, json=[])

    z.client = httpx.Client(transport=httpx.MockTransport(handler))
    notes = z.annotations("ATT1")
    assert notes[0]["key"] == "AN1" and notes[0]["annotationPageLabel"] == "47"
    assert [n["key"] for n in z.child_notes("AAA")] == ["NOTE1"]
    # The attachment that holds the annotations is remembered on each item.
    z2 = make_client(tmp_path / "again", [])
    items = z2.items(collection="Review")
    assert items[0].attachment_key == "ATT1"


def _paging_client(tmp_path, children_by_parent, default_limit=25):
    """A local API that, like the web API, returns only `default_limit` rows unless
    a `limit` is given (at most 100), and honours `start`."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if not path.endswith("/children"):
            return httpx.Response(404)
        parent = path.split("/")[-2]
        rows = children_by_parent.get(parent, [])
        limit = min(int(request.url.params.get("limit", default_limit)), 100)
        start = int(request.url.params.get("start", 0))
        return httpx.Response(200, json=rows[start : start + limit])

    z = Zotero(ZoteroSettings(data_dir=str(tmp_path / "Zotero")))
    z.client = httpx.Client(transport=httpx.MockTransport(handler))
    return z


def test_a_heavily_annotated_pdf_is_not_truncated_at_the_default_page_size(tmp_path):
    marks = [
        {"key": f"AN{i}", "data": {"itemType": "annotation", "annotationText": f"t{i}"}}
        for i in range(130)
    ]
    notes = [
        {"key": f"N{i}", "data": {"itemType": "note", "note": f"<p>{i}</p>"}}
        for i in range(40)
    ]
    z = _paging_client(tmp_path, {"ATT1": marks, "AAA": notes})
    assert len(z.annotations("ATT1")) == 130
    assert len(z.child_notes("AAA")) == 40


def test_the_attachment_is_found_even_after_many_other_children(tmp_path):
    storage = tmp_path / "Zotero" / "storage" / "PDFKEY"
    storage.mkdir(parents=True)
    (storage / "book.pdf").write_bytes(b"%PDF-1.4")
    notes = [
        {"key": f"N{i}", "data": {"itemType": "note", "note": "x"}} for i in range(60)
    ]
    pdf = {
        "key": "PDFKEY",
        "data": {
            "itemType": "attachment",
            "key": "PDFKEY",
            "linkMode": "imported_file",
            "contentType": "application/pdf",
            "filename": "book.pdf",
        },
    }
    z = _paging_client(tmp_path, {"AAA": [*notes, pdf]})
    path, note, key = z._best_file("AAA")
    assert path == storage / "book.pdf" and note == "" and key == "PDFKEY"


def test_linked_url_only_counts_as_no_attachment(tmp_path):
    url = {
        "key": "URL1",
        "data": {
            "itemType": "attachment",
            "key": "URL1",
            "linkMode": "linked_url",
            "contentType": "text/html",
            "url": "https://example.org/book",
        },
    }
    z = _paging_client(tmp_path, {"AAA": [url]})
    assert z._best_file("AAA") == (None, NO_ATTACHMENT, "")


def test_a_missing_file_attachment_is_not_metadata_only(tmp_path):
    missing = {
        "key": "PDFKEY",
        "data": {
            "itemType": "attachment",
            "key": "PDFKEY",
            "linkMode": "imported_file",
            "contentType": "application/pdf",
            "filename": "gone.pdf",
        },
    }
    z = _paging_client(tmp_path, {"AAA": [missing]})
    assert z._best_file("AAA") == (None, "attachment file not found on disk", "")
