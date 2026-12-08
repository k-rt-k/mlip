from types import SimpleNamespace
import sys

from spotify.src.embeddings import Clap


def test_clap_uses_the_pinned_revision_for_model_and_processor(monkeypatch):
    calls = []

    class Model:
        def eval(self):
            return self

        def to(self, device):
            return self

    def load_model(repo, **kwargs):
        calls.append((repo, kwargs))
        return Model()

    def load_processor(repo, **kwargs):
        calls.append((repo, kwargs))

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        ClapModel=SimpleNamespace(from_pretrained=load_model),
        ClapProcessor=SimpleNamespace(from_pretrained=load_processor),
    ))

    Clap(device="cpu", revision="pinned-revision")

    assert calls == [(Clap.repo, {"revision": "pinned-revision"})] * 2


def test_encoder_health_reports_its_revision():
    import json
    import threading
    import urllib.request
    from http.server import HTTPServer

    from evaluation_app.encoder_service import make_handler

    server = HTTPServer(("127.0.0.1", 0), make_handler(None, "pinned-revision"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/health", timeout=5) as response:
            body = json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()
    assert body == {"ready": True, "device": "cpu", "revision": "pinned-revision"}
