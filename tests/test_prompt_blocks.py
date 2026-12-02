"""ACP prompt blocks from Hermes messages. Cache files only."""

from __future__ import annotations

import base64
import os
from pathlib import Path

import prompt_blocks
from prompt_blocks import build_acp_prompt


def _home(tmp_path: Path, monkeypatch) -> dict[str, Path]:
    home = tmp_path / "hh"
    roots = {
        "native": home / "cache" / "documents" / "native-inputs",
        "images": home / "cache" / "images",
        "audio": home / "cache" / "audio",
        "videos": home / "cache" / "videos",
    }
    for path in roots.values():
        path.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    roots["home"] = home
    return roots


def _png() -> bytes:
    return b"\x89PNG\r\n\x1a\n" + b"png-body"


def test_string_and_seed_leave_plain_text_free_of_seed(monkeypatch, tmp_path: Path) -> None:
    _home(tmp_path, monkeypatch)
    plain, blocks = build_acp_prompt("hello", seed="SEED")
    assert plain == "hello"
    assert blocks == [{"type": "text", "text": "SEED\n\nhello"}]
    empty_plain, empty_blocks = build_acp_prompt("")
    assert empty_plain == ""
    assert empty_blocks == [{"type": "text", "text": ""}]


def test_list_plain_text_skips_image_bytes(monkeypatch, tmp_path: Path) -> None:
    _home(tmp_path, monkeypatch)
    raw = _png()
    payload = base64.b64encode(raw).decode("ascii")
    message = [
        {"type": "text", "text": "see"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{payload}"}},
    ]
    plain, blocks = build_acp_prompt(message)
    assert plain == "see"
    assert payload not in plain
    assert blocks[0] == {"type": "text", "text": "see"}
    assert blocks[1]["type"] == "image"
    assert blocks[1]["mimeType"] == "image/png"
    assert base64.b64decode(blocks[1]["data"]) == raw


def test_cache_notes_become_native_blocks(monkeypatch, tmp_path: Path) -> None:
    roots = _home(tmp_path, monkeypatch)
    png = roots["images"] / "shot.png"
    png.write_bytes(_png())
    text = roots["native"] / "notes.txt"
    text.write_text("cached note\n", encoding="utf-8")
    pdf = roots["native"] / "file.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    audio = roots["audio"] / "clip.mp3"
    audio.write_bytes(b"ID3audio")
    video = roots["videos"] / "clip.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    message = "\n".join([
        f"[Image attached at: {png}]",
        (
            "[The user sent a text document: 'notes.txt'. It is saved at: "
            f"{text}. Its content is not inlined here. Read the cached file yourself "
            "before answering when the user's request involves its contents.]"
        ),
        (
            "[The user sent a document: 'file.pdf'. It is saved at: "
            f"{pdf}. Its text is not inlined here (it's a binary format such as PDF or DOCX). "
            "To read it, extract the document's text yourself.]"
        ),
        (
            "[The user sent an audio file attachment: 'clip.mp3'. It is saved at: "
            f"{audio}. Its content is not inlined here. If the user's request involves "
            "what the audio contains, transcribe or process it yourself.]"
        ),
        (
            "[The user sent a video attachment: 'clip.mp4'. It is saved at: "
            f"{video}. Its content is not inlined here. If the user's request involves "
            "what the video contains, inspect or process it yourself.]"
        ),
    ])
    plain, blocks = build_acp_prompt(message)
    assert plain == message
    kinds = [block["type"] for block in blocks]
    assert kinds == ["text", "image", "resource", "resource_link", "resource_link", "resource_link"]
    assert blocks[1]["mimeType"] == "image/png"
    assert blocks[2]["resource"]["text"] == "cached note\n"
    assert blocks[2]["resource"]["mimeType"] == "text/plain"
    assert blocks[3]["mimeType"] == "application/pdf"
    assert blocks[3]["name"] == "file.pdf"
    assert blocks[4]["mimeType"] == "audio/mpeg"
    assert blocks[5]["mimeType"] == "video/mp4"
    assert "png-body" not in plain


def test_inlined_text_is_a_link_and_duplicate_image_bytes_collapse(monkeypatch, tmp_path: Path) -> None:
    roots = _home(tmp_path, monkeypatch)
    png = roots["images"] / "shot.png"
    raw = _png()
    png.write_bytes(raw)
    text = roots["native"] / "notes.txt"
    text.write_text("already here\n", encoding="utf-8")
    payload = base64.b64encode(raw).decode("ascii")
    message = [
        {
            "type": "text",
            "text": (
                f"[Image attached at: {png}]\n"
                "[The user sent a text document: 'notes.txt'. Its content has been included below. "
                f"The file is also saved at: {text}]"
            ),
        },
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{payload}"}},
    ]
    _plain, blocks = build_acp_prompt(message)
    images = [block for block in blocks if block["type"] == "image"]
    assert len(images) == 1
    links = [block for block in blocks if block["type"] == "resource_link"]
    assert len(links) == 1
    assert links[0]["name"] == "notes.txt"
    assert not any(block["type"] == "resource" for block in blocks)


def test_paths_outside_the_cache_are_not_read(monkeypatch, tmp_path: Path) -> None:
    roots = _home(tmp_path, monkeypatch)
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"SECRET-BYTES")
    link = roots["images"] / "escape.png"
    link.symlink_to(secret)
    opened: list[str] = []
    real_open = os.open

    def _guard(path, flags, *args, **kwargs):
        opened.append(os.path.abspath(path))
        if os.path.abspath(path) == str(secret):
            raise AssertionError("opened a file outside the cache")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _guard)
    escaped = os.path.normpath(str(roots["images"] / ".." / ".." / ".." / "secret.bin"))
    message = "\n".join([
        f"[Image attached at: {secret}]",
        f"[Image attached at: {link}]",
        f"[Image attached at: {escaped}]",
        "[Image attached at: ~/.hermes/.env]",
        "[Shared attachment] file: /etc/passwd",
    ])
    plain, blocks = build_acp_prompt(message)
    assert plain == message
    assert [block["type"] for block in blocks] == ["text"]
    assert b"SECRET-BYTES" not in plain.encode()
    assert str(secret) not in opened
    assert "SECRET-BYTES" not in str(blocks)


def test_remote_image_and_text_file_data_stay_inline(monkeypatch, tmp_path: Path) -> None:
    _home(tmp_path, monkeypatch)
    payload = base64.b64encode(b"hello file").decode("ascii")
    message = [
        {"type": "text", "text": "caption"},
        {"type": "image_url", "image_url": "https://example.com/a.png"},
        {"type": "file", "filename": "note.txt", "file_data": f"data:text/plain;base64,{payload}"},
        {"type": "input_audio", "input_audio": {"data": payload, "format": "mp3"}},
    ]
    plain, blocks = build_acp_prompt(message)
    assert plain == "caption"
    texts = [block.get("text") for block in blocks if block["type"] == "text"]
    assert "https://example.com/a.png" in "\n".join(texts)
    resources = [block for block in blocks if block["type"] == "resource"]
    assert resources[0]["resource"]["text"] == "hello file"
    assert any(block["type"] == "text" and "mp3" in str(block.get("text")) for block in blocks)
    assert not any(block["type"] == "image" for block in blocks)


def test_file_url_percent_encoded_traversal_is_not_read(monkeypatch, tmp_path: Path) -> None:
    roots = _home(tmp_path, monkeypatch)
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"SECRET-TRAVERSAL")
    opened: list[str] = []
    real_open = os.open

    def _guard(path, flags, *args, **kwargs):
        opened.append(os.path.abspath(path))
        if os.path.abspath(path) == str(secret):
            raise AssertionError("opened a file outside the cache")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _guard)
    encoded = "%2e%2e/%2e%2e/%2e%2e/" + secret.name
    url = roots["images"].as_uri() + "/" + encoded
    message = [{"type": "image_url", "image_url": {"url": url}}]
    plain, blocks = build_acp_prompt(message)
    assert plain == ""
    assert [block["type"] for block in blocks] == ["text"]
    assert "SECRET-TRAVERSAL" not in str(blocks)
    assert str(secret) not in opened


def test_uppercase_http_image_url_stays_a_text_note(monkeypatch, tmp_path: Path) -> None:
    import urllib.request

    _home(tmp_path, monkeypatch)

    def _no_fetch(*_args, **_kwargs):
        raise AssertionError("remote image was fetched")

    monkeypatch.setattr(urllib.request, "urlopen", _no_fetch)
    message = [
        {"type": "text", "text": "caption"},
        {"type": "image_url", "image_url": {"url": "HTTP://example.com/img.png"}},
    ]
    plain, blocks = build_acp_prompt(message)
    assert plain == "caption"
    assert not any(block["type"] == "image" for block in blocks)
    texts = "\n".join(block.get("text", "") for block in blocks if block["type"] == "text")
    assert "HTTP://example.com/img.png" in texts


def test_transcoded_image_url_is_not_duplicated_by_cache_hint(monkeypatch, tmp_path: Path) -> None:
    roots = _home(tmp_path, monkeypatch)
    cached = roots["images"] / "shot.heic"
    cached.write_bytes(b"\x00\x00\x00\x18ftypheic" + b"raw-heic-bytes")
    png = _png()
    payload = base64.b64encode(png).decode("ascii")
    pdf = roots["native"] / "file.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    message = [
        {
            "type": "text",
            "text": (
                f"[Image attached at: {cached}]\n"
                "[The user sent a document: 'file.pdf'. It is saved at: "
                f"{pdf}. Its text is not inlined here (it's a binary format such as PDF or DOCX). "
                "To read it, extract the document's text yourself.]"
            ),
        },
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{payload}"}},
    ]
    _plain, blocks = build_acp_prompt(message)
    images = [block for block in blocks if block["type"] == "image"]
    assert len(images) == 1
    assert base64.b64decode(images[0]["data"]) == png
    links = [block for block in blocks if block["type"] == "resource_link"]
    assert [block["name"] for block in links] == ["file.pdf"]


def test_seed_is_applied_after_note_scan(monkeypatch, tmp_path: Path) -> None:
    roots = _home(tmp_path, monkeypatch)
    png = roots["images"] / "later.png"
    png.write_bytes(_png())
    plain, blocks = build_acp_prompt("hello", seed=f"[Image attached at: {png}]")
    assert plain == "hello"
    assert blocks == [{"type": "text", "text": f"[Image attached at: {png}]\n\nhello"}]
    assert prompt_blocks.MAX_IMAGE_BYTES == 20 * 1024 * 1024
