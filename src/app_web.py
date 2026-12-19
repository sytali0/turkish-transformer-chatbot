"""
4 Modeli Yan Yana Kıyaslayan Çok İş Parçacıklı Canlı Web Arayüzü (http://localhost:7860).
Rozet metriklerini doğrudan `results/test_evaluation_summary.json` dosyasından dinamik okur.
"""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.inference import ask_all_models, load_all_models, load_summary_badges
from src.utils import configure_utf8_stdio


def _badge_text(models: dict, key: str) -> tuple[str, str, str]:
    info = models.get(key, {})
    if not info:
        return "Henüz değerlendirilmedi", "ROUGE-L: -", "Latency: -"
    nll = info.get("nll_metrics") or {}
    gen = info.get("generation_metrics") or {}
    lat = info.get("latency") or {}
    ppl_str = f"Word-PPL: {nll['word_ppl']}" if "word_ppl" in nll else "Retrieval Baseline"
    rouge_str = f"ROUGE-L: %{gen.get('rougeL', '-')}"
    lat_str = f"Test Lat: {lat.get('mean_ms', '-')} ms"
    return ppl_str, rouge_str, lat_str


def build_html_page(models: dict) -> str:
    b_full = _badge_text(models, "gpt2_full")
    b_lora = _badge_text(models, "gpt2_lora")
    b_lstm = _badge_text(models, "bilstm")
    b_tfidf = _badge_text(models, "tfidf")

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Türkçe Chatbot 4'lü Karşılaştırma — Seyit Ali Arslan</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f8fafc; --muted:#94a3b8; --blue:#3b82f6; --green:#10b981; --amber:#f59e0b; --purple:#8b5cf6; }}
  * {{ box-sizing:border-box; margin:0; padding:0; font-family:'Segoe UI',system-ui,sans-serif; }}
  body {{ background:var(--bg); color:var(--text); min-height:100vh; padding:24px; }}
  .container {{ max-width:1360px; margin:0 auto; }}
  .header {{ background:linear-gradient(135deg,#1e3a8a 0%,#0f172a 100%); border:1px solid var(--border); border-radius:14px; padding:20px 26px; margin-bottom:18px; }}
  .header h1 {{ font-size:1.3rem; margin-bottom:6px; }}
  .header p {{ font-size:0.9rem; color:#cbd5e1; }}
  .input-box {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px; margin-bottom:18px; }}
  .row {{ display:flex; gap:12px; }}
  input[type="text"] {{ flex:1; background:#0f172a; border:1px solid #475569; color:#fff; padding:12px 14px; border-radius:10px; font-size:1rem; }}
  button {{ background:var(--blue); color:#fff; border:none; padding:0 24px; border-radius:10px; font-weight:600; cursor:pointer; }}
  button:disabled {{ opacity:0.5; cursor:wait; }}
  .chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }}
  .chip {{ background:#0f172a; border:1px solid var(--border); color:#cbd5e1; padding:6px 12px; border-radius:999px; font-size:0.8rem; cursor:pointer; }}
  .chip:hover {{ border-color:var(--blue); color:#fff; }}
  .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; }}
  @media (max-width:1100px) {{ .grid {{ grid-template-columns:repeat(2,1fr); }} }}
  @media (max-width:680px) {{ .grid {{ grid-template-columns:1fr; }} }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:18px; display:flex; flex-direction:column; min-height:240px; }}
  .m1 {{ border-top:4px solid var(--blue); }} .m2 {{ border-top:4px solid var(--green); }}
  .m3 {{ border-top:4px solid var(--amber); }} .m4 {{ border-top:4px solid var(--purple); }}
  .title {{ font-size:1rem; font-weight:700; margin-bottom:8px; }}
  .badges {{ display:flex; flex-wrap:wrap; gap:5px; margin-bottom:12px; }}
  .badge {{ font-size:0.73rem; padding:3px 8px; border-radius:6px; background:#0f172a; border:1px solid var(--border); color:#cbd5e1; }}
  .reply {{ flex:1; background:#0f172a; border-radius:10px; padding:12px; font-size:0.93rem; line-height:1.5; }}
  .lat {{ margin-top:10px; font-size:0.82rem; color:var(--muted); display:flex; justify-content:space-between; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>Önceden Eğitilmiş Türkçe Modellerle İnce Ayar Tabanlı Chatbot &amp; Seq2Seq Karşılaştırmalı Analizi</h1>
    <p>Öğrenci: <b>Seyit Ali Arslan (240711024)</b> | Atatürk Üniversitesi, Yapay Zeka ve Veri Mühendisliği | Deep Learning</p>
  </div>
  <div class="input-box">
    <div class="row">
      <input id="qIn" type="text" placeholder="Türkçe sorunuzu yazın..." value="Kargom 5 gündür teslim edilmedi, ne yapmalıyım?" onkeydown="if(event.key==='Enter') askModels()" />
      <button id="btn" onclick="askModels()">4 Modele Sor</button>
    </div>
    <div class="chips">
      <span class="chip" onclick="setQ(this.innerText)">Kargom 5 gündür teslim edilmedi, ne yapmalıyım?</span>
      <span class="chip" onclick="setQ(this.innerText)">Faturamda ödeme hatası görünüyor, ne yapmalıyım?</span>
      <span class="chip" onclick="setQ(this.innerText)">Lale Devri hangi yıllar arasında ve hangi antlaşma ile başlamıştır?</span>
      <span class="chip" onclick="setQ(this.innerText)">Günde kaç saat uyumak sağlıklıdır?</span>
    </div>
  </div>
  <div class="grid">
    <div class="card m1">
      <div class="title">Model 1: Full FT GPT-2</div>
      <div class="badges"><span class="badge">{b_full[0]}</span><span class="badge">{b_full[1]}</span><span class="badge">{b_full[2]}</span></div>
      <div id="r1" class="reply">Yanıt bekleniyor...</div>
      <div class="lat"><span>Canlı Gecikme:</span><b id="l1">- ms</b></div>
    </div>
    <div class="card m2">
      <div class="title">Model 2: LoRA / PEFT GPT-2</div>
      <div class="badges"><span class="badge">{b_lora[0]}</span><span class="badge">{b_lora[1]}</span><span class="badge">{b_lora[2]}</span></div>
      <div id="r2" class="reply">Yanıt bekleniyor...</div>
      <div class="lat"><span>Canlı Gecikme:</span><b id="l2">- ms</b></div>
    </div>
    <div class="card m3">
      <div class="title">DL Baseline: Seq2Seq Bi-LSTM</div>
      <div class="badges"><span class="badge">{b_lstm[0]}</span><span class="badge">{b_lstm[1]}</span><span class="badge">{b_lstm[2]}</span></div>
      <div id="r3" class="reply">Yanıt bekleniyor...</div>
      <div class="lat"><span>Canlı Gecikme:</span><b id="l3">- ms</b></div>
    </div>
    <div class="card m4">
      <div class="title">Klasik Baseline: TF-IDF Retrieval</div>
      <div class="badges"><span class="badge">{b_tfidf[0]}</span><span class="badge">{b_tfidf[1]}</span><span class="badge">{b_tfidf[2]}</span></div>
      <div id="r4" class="reply">Yanıt bekleniyor...</div>
      <div class="lat"><span>Canlı Gecikme:</span><b id="l4">- ms</b></div>
    </div>
  </div>
</div>
<script>
function setQ(t) {{ document.getElementById('qIn').value = t; askModels(); }}
async function askModels() {{
  const q = document.getElementById('qIn').value.trim();
  if (!q) return;
  const btn = document.getElementById('btn');
  btn.disabled = true; btn.innerText = 'Üretiliyor...';
  try {{
    const res = await fetch('/api/ask', {{ method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{question:q}}) }});
    const d = await res.json();
    if (!res.ok) {{ throw new Error(d.error || ('HTTP ' + res.status)); }}
    document.getElementById('r1').innerText = d.gpt2_full.reply; document.getElementById('l1').innerText = d.gpt2_full.latency_ms + ' ms';
    document.getElementById('r2').innerText = d.gpt2_lora.reply; document.getElementById('l2').innerText = d.gpt2_lora.latency_ms + ' ms';
    document.getElementById('r3').innerText = d.bilstm.reply;    document.getElementById('l3').innerText = d.bilstm.latency_ms + ' ms';
    document.getElementById('r4').innerText = d.tfidf.reply;     document.getElementById('l4').innerText = d.tfidf.latency_ms + ' ms';
  }} catch (err) {{
    document.getElementById('r1').innerText = 'Hata: ' + err.message;
  }} finally {{ btn.disabled = false; btn.innerText = '4 Modele Sor'; }}
}}
</script>
</body>
</html>"""


def create_web_server(
    bundle: dict,
    models_badges: dict | None = None,
    port: int = 7860,
    ask_fn=None,
) -> ThreadingHTTPServer:
    """Test edilebilir çok iş parçacıklı HTTP sunucu örneği döndürür."""
    html_bytes = build_html_page(models_badges or {}).encode("utf-8")
    infer_lock = threading.Lock()
    caller = ask_fn or ask_all_models

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            self._send_json(404, {"error": "Not Found"})

        def do_POST(self):
            if self.path != "/api/ask":
                self._send_json(404, {"error": "Not Found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    raise ValueError("Boş istek gövdesi.")
                raw_body = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw_body)
                if not isinstance(body, dict) or not str(body.get("question", "")).strip():
                    raise ValueError("'question' alanı boş olamaz.")
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"Geçersiz JSON isteği: {exc}"})
                return

            with infer_lock:
                res = caller(str(body["question"]).strip(), bundle)
            self._send_json(200, res)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def run_web_server(port: int = 7860, open_browser: bool = True) -> None:
    import torch

    configure_utf8_stdio()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_all_models(device)
    server = create_web_server(bundle, models_badges=load_summary_badges(), port=port)
    url = f"http://localhost:{port}"
    print(f"Web arayüzü hazır: {url}")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4 Model Karşılaştırmalı Web Arayüzü")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    run_web_server(port=args.port, open_browser=not args.no_browser)
