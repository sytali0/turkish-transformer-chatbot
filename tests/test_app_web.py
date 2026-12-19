import json
import threading
import urllib.error
import urllib.request

from src.app_web import create_web_server


def _fake_ask(question: str, bundle: dict) -> dict:
    return {
        "question": question,
        "gpt2_full": {"reply": f"full:{question}", "latency_ms": 10.0},
        "gpt2_lora": {"reply": f"lora:{question}", "latency_ms": 12.0},
        "bilstm": {"reply": f"lstm:{question}", "latency_ms": 5.0},
        "tfidf": {"reply": f"tfidf:{question}", "latency_ms": 1.0},
    }


def test_app_web_endpoints():
    server = create_web_server(bundle={}, models_badges={}, port=0, ask_fn=_fake_ask)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # GET /health
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8")) == {"status": "ok"}

        # GET /
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "4 Modele Sor" in html

        # POST /api/ask valid
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/ask",
            data=json.dumps({"question": "Merhaba"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["gpt2_full"]["reply"] == "full:Merhaba"

        # POST /api/ask malformed JSON -> 400
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/ask",
            data=b"{not-json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req)
            assert False, "Expected HTTP 400"
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # POST /unknown -> 404
        nf_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/unknown",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(nf_req)
            assert False, "Expected HTTP 404"
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        server.shutdown()
        server.server_close()
