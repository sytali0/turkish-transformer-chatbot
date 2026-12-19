"""
Kapsamlı Test Kümesi Değerlendirme Modülü (`data/test.csv` — Ayrılmış Test Örnekleri).
Tüm 5 modeli (TF-IDF, Bi-LSTM, Zero-Shot GPT-2, Full FT GPT-2, LoRA GPT-2)
özdeş kod çözme (decoding: num_beams=2, min_len=5, max_len=48, rep_penalty=1.2, no_repeat_ngram=3),
tokenizer-bağımsız NLL metrikleri (Word-PPL, BPC), anlamsal metrik (BERTScore-F1) ve
eşleştirilmiş bootstrap anlamlılık testi ile kıyaslar.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.dataset import TurkishBiLSTMDataset, TurkishGPT2DialogueDataset, collate_gpt2_dynamic
from src.model import (
    DEFAULT_GPT2_MODEL,
    Seq2SeqBiLSTM,
    TFIDFRetrievalChatbot,
    generate_gpt2_reply,
    load_gpt2_checkpoint,
)
from src.train import evaluate_bilstm_nll, evaluate_gpt2_nll
from src.utils import (
    DEFAULT_SEED,
    compute_bertscore,
    compute_generation_metrics,
    compute_per_sample_rouge_l,
    compute_per_sample_token_f1,
    configure_utf8_stdio,
    get_env_info,
    paired_bootstrap_test,
    set_seed,
)

SHARED_DECODING = {
    "num_beams": 2,
    "do_sample": False,
    "min_new_tokens": 5,
    "max_new_tokens": 48,
    "repetition_penalty": 1.2,
    "no_repeat_ngram_size": 3,
}


def select_stratified_subset(df: pd.DataFrame, n: int = 500, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Kaynak dağılımını koruyarak sabit tohumlu alt küme seçer."""
    if n >= len(df):
        return df.copy().reset_index(drop=True)
    if "kaynak" in df.columns and df["kaynak"].value_counts().min() >= 2:
        _, sub = train_test_split(df, test_size=n, random_state=seed, stratify=df["kaynak"])
        return sub.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def _latency_stats(latencies: list[float]) -> dict:
    arr = np.array(latencies, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "std_ms": round(float(arr.std()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def _load_optional_json(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _attach_bertscore(gen_metrics: dict, preds: pd.DataFrame, mkey: str, refs: list[str], hyps: list[str], device: torch.device) -> None:
    bs = compute_bertscore(refs, hyps, device=str(device))
    if bs is not None:
        gen_metrics["bertscore_f1"] = bs["mean_f1"]
        preds[f"{mkey}_bertscore_f1"] = bs["per_sample_f1"]


def evaluate_all_on_test(
    test_csv: str = "data/test.csv",
    gen_sample_size: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Tüm modelleri held-out test kümesi üzerinde özdeş koşullarda değerlendirir."""
    configure_utf8_stdio()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_df = pd.read_csv(test_csv)
    gen_df = select_stratified_subset(test_df, n=gen_sample_size, seed=seed)

    tfidf_hist = _load_optional_json("results/tfidf_train_summary.json")
    bilstm_hist = _load_optional_json("results/bilstm_train_history.json")
    full_hist = _load_optional_json("results/gpt2_full_train_history.json")
    lora_hist = _load_optional_json("results/gpt2_lora_train_history.json")

    preds = pd.DataFrame({
        "sample_id": range(len(gen_df)),
        "girdi": gen_df["girdi"].astype(str).tolist(),
        "yanit": gen_df["yanit"].astype(str).tolist(),
        "kaynak": gen_df["kaynak"].astype(str).tolist() if "kaynak" in gen_df.columns else ["unknown"] * len(gen_df),
        "input_words": [len(str(x).split()) for x in gen_df["girdi"]],
        "target_words": [len(str(x).split()) for x in gen_df["yanit"]],
    })
    refs = preds["yanit"].tolist()
    queries = preds["girdi"].tolist()

    models_summary: dict[str, dict] = {}

    # 1. TF-IDF Retrieval Baseline
    print("\n[1/5] TF-IDF Retrieval Baseline test ediliyor...")
    tfidf_bot = TFIDFRetrievalChatbot.load("checkpoints/tfidf_baseline.pkl")
    _ = tfidf_bot.generate_reply("Merhaba")
    t_replies, t_lats = [], []
    for q in queries:
        rep, lat, _ = tfidf_bot.generate_reply(q)
        t_replies.append(rep)
        t_lats.append(lat)
    t_gen = compute_generation_metrics(refs, t_replies)
    _attach_bertscore(t_gen, preds, "tfidf", refs, t_replies, device)
    models_summary["tfidf"] = {
        "display_name": "Klasik Baseline: TF-IDF Retrieval",
        "total_parameters": 0,
        "trainable_parameters": 0,
        "trainable_percentage": 0.0,
        "vocab_features": tfidf_hist.get("vocab_features"),
        "total_train_time_sec": tfidf_hist.get("fit_time_sec"),
        "peak_vram_mb": 0.0,
        "nll_metrics": None,
        "generation_metrics": t_gen,
        "latency": _latency_stats(t_lats),
    }
    preds["tfidf_reply"] = t_replies
    preds["tfidf_latency_ms"] = t_lats
    preds["tfidf_rougeL"] = [compute_per_sample_rouge_l(r, h) for r, h in zip(refs, t_replies)]
    preds["tfidf_token_f1"] = [compute_per_sample_token_f1(r, h) for r, h in zip(refs, t_replies)]

    # 2. Seq2Seq Bi-LSTM + Bahdanau Attention (özdeş decoding)
    print("[2/5] DL Baseline: Seq2Seq Bi-LSTM + Bahdanau Attention test ediliyor...")
    bpe_tok = Tokenizer.from_file("tokenizer/turkish_bpe_12k.json")
    pad_id = bpe_tok.token_to_id("[PAD]")
    bos_id = bpe_tok.token_to_id("[BOS]")
    eos_id = bpe_tok.token_to_id("[EOS]")

    bilstm_cfg = bilstm_hist.get("config", {})
    bilstm_max_len = int(bilstm_cfg.get("max_len", 96))
    bilstm_test_ds = TurkishBiLSTMDataset(test_csv, max_len=bilstm_max_len)
    bilstm_test_loader = DataLoader(bilstm_test_ds, batch_size=128, shuffle=False)

    bilstm_model = Seq2SeqBiLSTM(
        vocab_size=bpe_tok.get_vocab_size(),
        embed_dim=bilstm_cfg.get("embed_dim", 256),
        hidden_dim=bilstm_cfg.get("hidden_dim", 256),
        num_layers=bilstm_cfg.get("num_layers", 2),
        dropout=bilstm_cfg.get("dropout", 0.2),
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        bidirectional=bilstm_cfg.get("bidirectional", True),
        use_attention=bilstm_cfg.get("use_attention", True),
    ).to(device)
    bilstm_model.load_state_dict(
        torch.load("checkpoints/baseline_seq2seq_lstm.pt", map_location=device, weights_only=True)
    )
    bilstm_model.eval()

    bilstm_nll = evaluate_bilstm_nll(bilstm_model, bilstm_test_loader, device, pad_id)
    for _ in range(3):
        _ = bilstm_model.generate_reply(
            [bos_id] + bpe_tok.encode("Merhaba").ids + [eos_id],
            bpe_tok,
            max_len=16,
            min_len=3,
            num_beams=SHARED_DECODING["num_beams"],
            device=device,
        )

    b_replies, b_lats = [], []
    for q in queries:
        enc_ids = [bos_id] + bpe_tok.encode(q).ids[: bilstm_max_len - 2] + [eos_id]
        rep, lat, _, _, _ = bilstm_model.generate_reply(
            enc_ids,
            bpe_tok,
            max_len=SHARED_DECODING["max_new_tokens"],
            min_len=SHARED_DECODING["min_new_tokens"],
            num_beams=SHARED_DECODING["num_beams"],
            repetition_penalty=SHARED_DECODING["repetition_penalty"],
            no_repeat_ngram_size=SHARED_DECODING["no_repeat_ngram_size"],
            device=device,
        )
        b_replies.append(rep)
        b_lats.append(lat)
    b_gen = compute_generation_metrics(refs, b_replies)
    _attach_bertscore(b_gen, preds, "bilstm", refs, b_replies, device)
    models_summary["bilstm"] = {
        "display_name": "DL Baseline: 2-Layer Seq2Seq Bi-LSTM + Attention",
        "total_parameters": bilstm_hist.get("total_parameters", sum(p.numel() for p in bilstm_model.parameters())),
        "trainable_parameters": bilstm_hist.get("trainable_parameters", sum(p.numel() for p in bilstm_model.parameters())),
        "trainable_percentage": 100.0,
        "best_epoch": bilstm_hist.get("best_epoch"),
        "max_len": bilstm_max_len,
        "total_train_time_sec": bilstm_hist.get("total_train_time_sec"),
        "peak_vram_mb": bilstm_hist.get("peak_vram_mb"),
        "nll_metrics": bilstm_nll,
        "generation_metrics": b_gen,
        "latency": _latency_stats(b_lats),
    }
    preds["bilstm_reply"] = b_replies
    preds["bilstm_latency_ms"] = b_lats
    preds["bilstm_rougeL"] = [compute_per_sample_rouge_l(r, h) for r, h in zip(refs, b_replies)]
    preds["bilstm_token_f1"] = [compute_per_sample_token_f1(r, h) for r, h in zip(refs, b_replies)]
    del bilstm_model
    torch.cuda.empty_cache()

    # GPT-2 Test DataLoader (her 3 GPT-2 varyantı için ortak)
    gpt2_max_len = int(full_hist.get("config", {}).get("max_len", 128))
    gpt2_tok = AutoTokenizer.from_pretrained(DEFAULT_GPT2_MODEL)
    if gpt2_tok.pad_token is None:
        gpt2_tok.pad_token = gpt2_tok.eos_token
    gpt2_test_ds = TurkishGPT2DialogueDataset(test_csv, gpt2_tok, max_len=gpt2_max_len, mask_prompt=True)
    gpt2_test_loader = DataLoader(gpt2_test_ds, batch_size=32, shuffle=False, collate_fn=collate_gpt2_dynamic)

    lora_r_label = lora_hist.get("config", {}).get("lora_r", 16)
    gpt2_variants = [
        ("gpt2_zeroshot", "Zero-Shot Turkish-GPT-2 (İnce Ayarsız)", DEFAULT_GPT2_MODEL, False, {}),
        ("gpt2_full", "Model 1: Full Fine-Tuned Turkish-GPT-2", "checkpoints/finetuned_gpt2_turkish", False, full_hist),
        ("gpt2_lora", f"Model 2: LoRA / PEFT Turkish-GPT-2 (r={lora_r_label})", "checkpoints/lora_gpt2_turkish", True, lora_hist),
    ]

    for idx, (mkey, mname, mpath, is_lora, hist) in enumerate(gpt2_variants, start=3):
        print(f"[{idx}/5] {mname} test ediliyor...")
        mod, tok = load_gpt2_checkpoint(mpath, device=device, is_lora=is_lora)
        nll_res = evaluate_gpt2_nll(mod, gpt2_test_loader, device)

        for _ in range(3):
            _ = generate_gpt2_reply(mod, tok, "Merhaba nasılsın?", device, max_new_tokens=16)

        m_replies, m_lats = [], []
        for q in queries:
            rep, lat = generate_gpt2_reply(
                mod,
                tok,
                q,
                device,
                max_new_tokens=SHARED_DECODING["max_new_tokens"],
                min_new_tokens=SHARED_DECODING["min_new_tokens"],
                num_beams=SHARED_DECODING["num_beams"],
                do_sample=SHARED_DECODING["do_sample"],
                repetition_penalty=SHARED_DECODING["repetition_penalty"],
                no_repeat_ngram_size=SHARED_DECODING["no_repeat_ngram_size"],
            )
            m_replies.append(rep)
            m_lats.append(lat)

        gen_res = compute_generation_metrics(refs, m_replies)
        _attach_bertscore(gen_res, preds, mkey, refs, m_replies, device)
        total_p = hist.get("total_parameters", sum(p.numel() for p in mod.parameters()))
        train_p = hist.get("trainable_parameters", 0 if mkey == "gpt2_zeroshot" else total_p)
        models_summary[mkey] = {
            "display_name": mname,
            "total_parameters": total_p,
            "trainable_parameters": train_p,
            "trainable_percentage": hist.get("trainable_percentage", 0.0 if mkey == "gpt2_zeroshot" else 100.0),
            "best_epoch": hist.get("best_epoch", 0),
            "max_len": gpt2_max_len,
            "total_train_time_sec": hist.get("total_train_time_sec", 0.0),
            "peak_vram_mb": hist.get("peak_vram_mb", 0.0),
            "nll_metrics": nll_res,
            "generation_metrics": gen_res,
            "latency": _latency_stats(m_lats),
        }
        preds[f"{mkey}_reply"] = m_replies
        preds[f"{mkey}_latency_ms"] = m_lats
        preds[f"{mkey}_rougeL"] = [compute_per_sample_rouge_l(r, h) for r, h in zip(refs, m_replies)]
        preds[f"{mkey}_token_f1"] = [compute_per_sample_token_f1(r, h) for r, h in zip(refs, m_replies)]
        del mod
        torch.cuda.empty_cache()

    # Eşleştirilmiş bootstrap anlamlılık testleri (N=500)
    comparisons = [
        ("gpt2_full", "bilstm"),
        ("gpt2_full", "gpt2_lora"),
        ("gpt2_lora", "bilstm"),
        ("gpt2_full", "tfidf"),
    ]
    significance: dict[str, dict] = {}
    for a, b in comparisons:
        entry = {
            "rougeL": paired_bootstrap_test(preds[f"{a}_rougeL"], preds[f"{b}_rougeL"], seed=seed),
        }
        if f"{a}_bertscore_f1" in preds.columns and f"{b}_bertscore_f1" in preds.columns:
            entry["bertscore_f1"] = paired_bootstrap_test(
                preds[f"{a}_bertscore_f1"], preds[f"{b}_bertscore_f1"], seed=seed
            )
        significance[f"{a}_vs_{b}"] = entry

    os.makedirs("results", exist_ok=True)
    preds.to_csv("results/test_predictions.csv", index=False, encoding="utf-8-sig")

    full_report = {
        "environment": get_env_info(seed),
        "test_set_total_samples": len(test_df),
        "generation_eval_samples": len(gen_df),
        "decoding_config": {
            "prompt_template": "Kullanıcı: {girdi}\\nAsistan: ",
            "eos_forbidden": False,
            "shared_decoding": SHARED_DECODING,
            "bilstm_max_len": bilstm_max_len,
            "gpt2_max_len": gpt2_max_len,
        },
        "models": models_summary,
        "statistical_significance": significance,
    }
    with open("results/test_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    print("\n=== TEST SONUÇLARI ÖZETİ ===")
    for _, v in models_summary.items():
        nll = v["nll_metrics"] or {}
        gen = v["generation_metrics"]
        bs_str = f"{gen.get('bertscore_f1', '-'):<5}"
        print(
            f"{v['display_name']:<48} | Loss={str(nll.get('loss', '-')):<6} | "
            f"WordPPL={str(nll.get('word_ppl', '-')):<7} | BPC={str(nll.get('bpc', '-')):<6} | "
            f"RL={gen['rougeL']:<5} | BS={bs_str} | Punct={gen['ends_with_punct_pct']:<5}% | "
            f"Rep={gen['bigram_repeat_rate_pct']:<5}% | Lat={v['latency']['mean_ms']}ms"
        )
    return full_report


if __name__ == "__main__":
    evaluate_all_on_test()
