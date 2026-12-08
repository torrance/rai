"""The local PyTorch build matches the backend selected at install time.

The default dependency group installs the CPU/MPS build. The `cuda` and
`rocm-gfx*` groups opt into local GPU inference, and Docling uses the GPU
automatically when it is visible. Its model weights are kept inside the harness
folder.
"""

from __future__ import annotations

import pytest

from rai.config import MODEL_CACHE, ollama_host

pytestmark = pytest.mark.live


def test_torch_backend_is_usable():
    torch = pytest.importorskip("torch", reason="run `uv sync`")
    gpu_build = (
        torch.version.cuda is not None
        or getattr(torch.version, "hip", None) is not None
    )
    if gpu_build:
        assert torch.cuda.is_available(), (
            f"PyTorch is a {torch.__version__} GPU build, but no GPU is visible"
        )
    else:
        assert not torch.cuda.is_available()


def test_docling_cache_is_configured_inside_the_harness(tmp_path):
    pytest.importorskip("docling", reason="run `uv sync`")
    import os

    import pymupdf

    from rai.extract import extract

    assert os.environ.get("HF_HOME") == str(MODEL_CACHE), (
        "HF_HOME is set elsewhere in your shell; Docling's models will be cached "
        "there instead of inside the harness folder"
    )
    path = tmp_path / "one.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "A short page of text. " * 20)
    doc.save(path)
    result = extract(path, pdf_engine="docling")
    assert result.blocks
    # The cache is created lazily, when Docling actually downloads a model;
    # this synthetic PDF may be handled without one.


def test_the_embedding_service_is_reached_over_the_network(ollama, project):
    """Informational: confirms which Ollama the harness uses for embeddings."""
    version = ollama.get("/api/version").json().get("version", "?")
    print(f"Ollama {version} at {ollama_host(project)}")
