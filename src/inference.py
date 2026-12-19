"""
4 Modeli Aynı Anda Çalıştıran Çıkarım ve Canlı CLI Sohbet Modülü:
  - Klasik Baseline : TF-IDF + Kosinüs Benzerliği Retrieval
  - DL Baseline     : 2-Katmanlı Seq2Seq Bi-LSTM + Bahdanau Attention
  - Model 1         : Full Fine-Tuned Turkish-GPT-2 (~124.4M)
  - Model 2         : LoRA / PEFT Turkish-GPT-2 (trainable EOS, merge_and_unload)
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from tokenizers import Tokenizer

from src.model import (
    DEFAULT_GPT2_MODEL,
    Seq2SeqBiLSTM,
    TFIDFRetrievalChatbot,
    generate_gpt2_reply,
    load_gpt2_checkpoint,
)
from src.utils import configure_utf8_stdio


def load_summary_badges(summary_path: str = "results/test_evaluation_summary.json") -> dict:
    """Test değerlendirme özetinden rozet metriklerini dinamik olarak okur."""
    if not os.path.exists(summary_path):
        return {}
    with open(summary_path, "r", encoding="utf-8") as f:
        return json.load(f).get("models", {})


def load_all_models(device: torch.device) -> dict:
    """Kayıtlı tüm modelleri belleğe yükler; eksik checkpoint varsa anlaşılır uyarı verir."""
    bundle = {
        "device": device,
        "tfidf": None,
        "bilstm": None,
        "bpe_tok": None,
        "bilstm_max_len": 96,
        "gpt2_full": None,
        "gpt2_lora": None,
        "gpt2_tok": None,
    }

    tfidf_ckpt = "checkpoints/tfidf_baseline.pkl"
    if os.path.exists(tfidf_ckpt):
        bundle["tfidf"] = TFIDFRetrievalChatbot.load(tfidf_ckpt)

    bpe_path = "tokenizer/turkish_bpe_12k.json"
    bilstm_ckpt = "checkpoints/baseline_seq2seq_lstm.pt"
    if os.path.exists(bpe_path) and os.path.exists(bilstm_ckpt):
        bpe_tok = Tokenizer.from_file(bpe_path)
        cfg = {}
        if os.path.exists("results/bilstm_train_history.json"):
            with open("results/bilstm_train_history.json", "r", encoding="utf-8") as f:
                cfg = json.load(f).get("config", {})
        bundle["bilstm_max_len"] = int(cfg.get("max_len", 96))
        bilstm = Seq2SeqBiLSTM(
            vocab_size=bpe_tok.get_vocab_size(),
            embed_dim=cfg.get("embed_dim", 256),
            hidden_dim=cfg.get("hidden_dim", 256),
            num_layers=cfg.get("num_layers", 2),
            dropout=cfg.get("dropout", 0.2),
            pad_id=bpe_tok.token_to_id("[PAD]"),
            bos_id=bpe_tok.token_to_id("[BOS]"),
            eos_id=bpe_tok.token_to_id("[EOS]"),
            bidirectional=cfg.get("bidirectional", True),
            use_attention=cfg.get("use_attention", True),
        ).to(device)
        bilstm.load_state_dict(torch.load(bilstm_ckpt, map_location=device, weights_only=True))
        bilstm.eval()
        bundle["bilstm"] = bilstm
        bundle["bpe_tok"] = bpe_tok

    full_dir = "checkpoints/finetuned_gpt2_turkish"
    if os.path.exists(full_dir):
        full_mod, gpt2_tok = load_gpt2_checkpoint(full_dir, device=device, is_lora=False)
        bundle["gpt2_full"] = full_mod
        bundle["gpt2_tok"] = gpt2_tok

    lora_dir = "checkpoints/lora_gpt2_turkish"
    if os.path.exists(lora_dir):
        lora_mod, gpt2_tok = load_gpt2_checkpoint(lora_dir, device=device, is_lora=True, base_model_name=DEFAULT_GPT2_MODEL)
        bundle["gpt2_lora"] = lora_mod
        if bundle["gpt2_tok"] is None:
            bundle["gpt2_tok"] = gpt2_tok

    if device.type == "cuda":
        if bundle["gpt2_full"] is not None:
            _ = generate_gpt2_reply(bundle["gpt2_full"], bundle["gpt2_tok"], "Merhaba", device, max_new_tokens=8)
        if bundle["gpt2_lora"] is not None:
            _ = generate_gpt2_reply(bundle["gpt2_lora"], bundle["gpt2_tok"], "Merhaba", device, max_new_tokens=8)

    missing = [k for k in ("tfidf", "bilstm", "gpt2_full", "gpt2_lora") if bundle[k] is None]
    if missing:
        print(f"Uyarı: Bazı model checkpoint'leri bulunamadı ({', '.join(missing)}). Eğitmek için: python -m src.train --model all")
    return bundle


def ask_all_models(question: str, bundle: dict, do_sample: bool = False) -> dict:
    """Verilen soruyu yüklü tüm modellere sorar ve yanıt + gecikme sözlüğü döndürür."""
    question = question.strip()
    device = bundle["device"]
    out = {"question": question}

    if bundle["tfidf"] is not None:
        rep, lat, sim = bundle["tfidf"].generate_reply(question)
        out["tfidf"] = {"reply": rep, "latency_ms": lat, "similarity": sim}
    else:
        out["tfidf"] = {"reply": "(Model eğitilmedi: python -m src.train --model tfidf)", "latency_ms": 0.0}

    if bundle["bilstm"] is not None and bundle["bpe_tok"] is not None:
        tok = bundle["bpe_tok"]
        b_max = int(bundle.get("bilstm_max_len", 96))
        enc_ids = [tok.token_to_id("[BOS]")] + tok.encode(question).ids[: b_max - 2] + [tok.token_to_id("[EOS]")]
        rep, lat, _, _, _ = bundle["bilstm"].generate_reply(
            enc_ids,
            tok,
            max_len=48,
            min_len=5,
            num_beams=2,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            device=device,
        )
        out["bilstm"] = {"reply": rep, "latency_ms": lat}
    else:
        out["bilstm"] = {"reply": "(Model eğitilmedi: python -m src.train --model bilstm)", "latency_ms": 0.0}

    if bundle["gpt2_full"] is not None and bundle["gpt2_tok"] is not None:
        rep, lat = generate_gpt2_reply(
            bundle["gpt2_full"], bundle["gpt2_tok"], question, device, do_sample=do_sample
        )
        out["gpt2_full"] = {"reply": rep, "latency_ms": lat}
    else:
        out["gpt2_full"] = {"reply": "(Model eğitilmedi: python -m src.train --model gpt2_full)", "latency_ms": 0.0}

    if bundle["gpt2_lora"] is not None and bundle["gpt2_tok"] is not None:
        rep, lat = generate_gpt2_reply(
            bundle["gpt2_lora"], bundle["gpt2_tok"], question, device, do_sample=do_sample
        )
        out["gpt2_lora"] = {"reply": rep, "latency_ms": lat}
    else:
        out["gpt2_lora"] = {"reply": "(Model eğitilmedi: python -m src.train --model gpt2_lora)", "latency_ms": 0.0}

    return out


def print_cli_comparison(res: dict) -> None:
    print("-" * 82)
    print(f"Soru                     : {res['question']}")
    print(f"[Model 1 - Full FT GPT-2]: {res['gpt2_full']['reply']}  [{res['gpt2_full']['latency_ms']} ms]")
    print(f"[Model 2 - LoRA GPT-2]   : {res['gpt2_lora']['reply']}  [{res['gpt2_lora']['latency_ms']} ms]")
    print(f"[DL Baseline - Bi-LSTM]  : {res['bilstm']['reply']}  [{res['bilstm']['latency_ms']} ms]")
    print(f"[Klasik - TF-IDF]        : {res['tfidf']['reply']}  [{res['tfidf']['latency_ms']} ms]")
    print("-" * 82)


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="4 Model Karşılaştırmalı Türkçe Chatbot CLI Demosu")
    parser.add_argument("--soru", type=str, default=None, help="Tek bir soru sorup çıkmak için kullanın.")
    parser.add_argument("--sample", action="store_true", help="Beam search yerine örnekleme (top_p=0.9, temp=0.7) kullan.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    bundle = load_all_models(device)

    if args.soru:
        res = ask_all_models(args.soru, bundle, do_sample=args.sample)
        print_cli_comparison(res)
        return

    print("Canlı sohbet başladı! Çıkmak için 'q' veya 'cikis' yazın.\n")
    while True:
        try:
            q = input("Sen: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("q", "quit", "exit", "cikis", "çıkış"):
            break
        if not q:
            continue
        res = ask_all_models(q, bundle, do_sample=args.sample)
        print_cli_comparison(res)


if __name__ == "__main__":
    main()
