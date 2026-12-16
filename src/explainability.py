"""
Açıklanabilir Yapay Zeka (XAI / Interpretability) Modülü (Yönerge Bölüm 13 — 5 Puan).
1. Seq2Seq Bi-LSTM Bahdanau Cross-Attention Hizalama Matrisleri
2. Full FT ve LoRA Turkish-GPT-2 Son Katman Self-Attention ve Gradient × Input Saliency Skorları

"Girdideki hangi kanıtlar modelin bu yanıtı üretmesine yol açtı?" sorusunu nicel ve görsel yanıtlar.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.model import DEFAULT_GPT2_MODEL, Seq2SeqBiLSTM, generate_gpt2_reply, load_gpt2_checkpoint
from src.utils import DEFAULT_SEED, PROMPT_TEMPLATE, configure_utf8_stdio, set_seed


def _decode_bpe_tokens(bpe_tok: Tokenizer, toks: list[str]) -> list[str]:
    out = []
    for t in toks:
        tid = bpe_tok.token_to_id(t)
        if tid is not None and t not in ("[PAD]", "[UNK]", "[BOS]", "[EOS]", "[SEP]"):
            dec = bpe_tok.decode([tid]).strip()
            out.append(dec if dec else t)
        else:
            out.append(t)
    return out


def _decode_gpt2_token_list(tokenizer, token_ids: list[int]) -> list[str]:
    return [tokenizer.decode([tid], clean_up_tokenization_spaces=False) for tid in token_ids]


def _extract_gpt2_xai(
    model_path: str,
    is_lora: bool,
    question: str,
    device: torch.device,
) -> dict:
    """Eager attention + Gradient × Input saliency çıkarır."""
    # Geri yayılım (gradient) kararlılığı için FP32 ve eager attention ile yükle
    tok = AutoTokenizer.from_pretrained(
        model_path if os.path.exists(os.path.join(model_path, "tokenizer_config.json")) else DEFAULT_GPT2_MODEL
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if is_lora:
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(DEFAULT_GPT2_MODEL, attn_implementation="eager")
        if len(tok) > base.config.vocab_size:
            base.resize_token_embeddings(len(tok))
        model = PeftModel.from_pretrained(base, model_path).merge_and_unload().to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, attn_implementation="eager")
        if len(tok) > model.config.vocab_size:
            model.resize_token_embeddings(len(tok))
        model = model.to(device)
    model.eval()

    prompt_str = PROMPT_TEMPLATE.format(girdi=question.strip())
    reply_text, _ = generate_gpt2_reply(model, tok, question, device, max_new_tokens=28, min_new_tokens=5, num_beams=2)

    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    reply_ids = tok.encode(reply_text, add_special_tokens=False)[:18]
    if not reply_ids:
        reply_ids = [tok.eos_token_id]

    full_ids = torch.tensor([prompt_ids + reply_ids], dtype=torch.long, device=device)
    p_len = len(prompt_ids)

    # 1. Son katman başlık-ortalamalı dikkat matrisi (yanıt -> prompt)
    with torch.no_grad():
        out = model(input_ids=full_ids, output_attentions=True)
        last_attn = out.attentions[-1][0].mean(dim=0)  # (seq, seq)
        cross_attn = last_attn[p_len:, :p_len].detach().cpu().numpy()

    # Sadece gerçek kullanıcı sorusunu ayır ("Kullanıcı:" ve "\nAsistan:" şablon tokenlarını hariç tut)
    prefix_len = len(tok.encode("Kullanıcı: ", add_special_tokens=False))
    suffix_len = len(tok.encode("\nAsistan: ", add_special_tokens=False))
    q_start = min(prefix_len, p_len - 1)
    q_end = max(q_start + 1, p_len - suffix_len)

    # 2. Gradient × Input L2-norm saliency (üretilen yanıt olasılıklarının prompt gömmelerine duyarlılığı)
    model.zero_grad(set_to_none=True)
    embed_layer = model.get_input_embeddings()
    inputs_embeds = embed_layer(full_ids).detach().requires_grad_(True)
    out_grad = model(inputs_embeds=inputs_embeds)
    logits = out_grad.logits[0]  # (seq, vocab)

    target_log_probs = torch.log_softmax(logits[p_len - 1 : p_len + len(reply_ids) - 1], dim=-1)
    target_toks = full_ids[0, p_len : p_len + len(reply_ids)]
    score = target_log_probs.gather(1, target_toks.unsqueeze(1)).sum()
    score.backward()

    grad_x_in = (inputs_embeds.grad[0, q_start:q_end] * inputs_embeds[0, q_start:q_end]).detach()
    saliency_raw = torch.norm(grad_x_in, p=2, dim=-1).cpu().numpy()
    saliency_norm = saliency_raw / max(1e-9, float(saliency_raw.sum()))

    q_attn_slice = cross_attn[:, q_start:q_end]
    q_attn_mean = q_attn_slice.mean(axis=0)
    q_attn_norm = q_attn_mean / max(1e-9, float(q_attn_mean.sum()))

    q_tokens = _decode_gpt2_token_list(tok, prompt_ids[q_start:q_end])
    r_tokens = _decode_gpt2_token_list(tok, reply_ids)

    top_sal_idx = np.argsort(saliency_norm)[::-1][:4]
    top_evidence = [
        {"token": q_tokens[i].strip() or q_tokens[i], "saliency": round(float(saliency_norm[i]), 4), "attention": round(float(q_attn_norm[i]), 4)}
        for i in top_sal_idx
    ]

    del model
    torch.cuda.empty_cache()

    return {
        "question": question,
        "generated_reply": reply_text,
        "question_tokens": q_tokens,
        "reply_tokens": r_tokens,
        "cross_attention_matrix": np.round(q_attn_slice, 4).tolist(),
        "attention_importance": np.round(q_attn_norm, 4).tolist(),
        "gradient_saliency": np.round(saliency_norm, 4).tolist(),
        "top_evidence_tokens": top_evidence,
    }


def _extract_bilstm_xai(questions: list[str], device: torch.device) -> list[dict]:
    bpe_tok = Tokenizer.from_file("tokenizer/turkish_bpe_12k.json")
    pad_id = bpe_tok.token_to_id("[PAD]")
    bos_id = bpe_tok.token_to_id("[BOS]")
    eos_id = bpe_tok.token_to_id("[EOS]")

    with open("results/bilstm_train_history.json", "r", encoding="utf-8") as f:
        cfg = json.load(f).get("config", {})

    model = Seq2SeqBiLSTM(
        vocab_size=bpe_tok.get_vocab_size(),
        embed_dim=cfg.get("embed_dim", 256),
        hidden_dim=cfg.get("hidden_dim", 256),
        num_layers=cfg.get("num_layers", 2),
        dropout=cfg.get("dropout", 0.2),
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        bidirectional=cfg.get("bidirectional", True),
        use_attention=cfg.get("use_attention", True),
    ).to(device)
    model.load_state_dict(torch.load("checkpoints/baseline_seq2seq_lstm.pt", map_location=device))
    model.eval()

    results = []
    for q in questions:
        enc_ids = [bos_id] + bpe_tok.encode(q).ids[:46] + [eos_id]
        reply, _, attn_mat, src_toks, gen_toks = model.generate_reply(enc_ids, bpe_tok, max_len=24, device=device)

        # [BOS] ve [EOS] hariç gerçek girdi belirteçlerini al
        if attn_mat is not None and len(src_toks) > 2:
            attn_inner = attn_mat[:, 1:-1]
            src_inner = _decode_bpe_tokens(bpe_tok, src_toks[1:-1])
        else:
            attn_inner = np.zeros((max(1, len(gen_toks)), max(1, len(src_toks))))
            src_inner = _decode_bpe_tokens(bpe_tok, src_toks)

        gen_clean = _decode_bpe_tokens(bpe_tok, gen_toks)
        mean_src_attn = attn_inner.mean(axis=0)
        mean_src_attn = mean_src_attn / max(1e-9, float(mean_src_attn.sum()))
        top_idx = np.argsort(mean_src_attn)[::-1][:4]

        results.append({
            "question": q,
            "generated_reply": reply,
            "source_tokens": src_inner,
            "generated_tokens": gen_clean,
            "bahdanau_attention_matrix": np.round(attn_inner, 4).tolist(),
            "mean_source_attention": np.round(mean_src_attn, 4).tolist(),
            "top_attended_tokens": [
                {"token": src_inner[i], "weight": round(float(mean_src_attn[i]), 4)} for i in top_idx
            ],
        })

    del model
    torch.cuda.empty_cache()
    return results


def run_explainability(seed: int = DEFAULT_SEED) -> dict:
    """Test kümesinden seçilen 2 örnek üzerinde Bi-LSTM ve GPT-2 XAI analizini çalıştırır."""
    configure_utf8_stdio()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_df = pd.read_csv("data/test.csv")
    # İki farklı alandan gerçek test sorusu seç (müşteri hizmetleri + kurumsal/bilgi)
    q1_candidates = test_df[test_df["kaynak"] == "customer_service_dialogues"]["girdi"].tolist()
    q2_candidates = test_df[test_df["kaynak"] == "ba2han_turkish_chat"]["girdi"].tolist()
    q1 = next((q for q in q1_candidates if 5 <= len(q.split()) <= 14), str(test_df.iloc[0]["girdi"]))
    q2 = next((q for q in q2_candidates if 7 <= len(q.split()) <= 15), str(test_df.iloc[1]["girdi"]))
    questions = [q1, q2]

    print(f"[XAI] Örnek 1: {q1}")
    print(f"[XAI] Örnek 2: {q2}")

    bilstm_xai = _extract_bilstm_xai(questions, device)
    full_xai = [_extract_gpt2_xai("checkpoints/finetuned_gpt2_turkish", False, q, device) for q in questions]
    lora_xai = [_extract_gpt2_xai("checkpoints/lora_gpt2_turkish", True, q, device) for q in questions]

    out = {
        "methodology": {
            "bilstm": "Bahdanau Additive Cross-Attention (alpha_{tj}) ağırlık matrisi",
            "gpt2": "Son katman başlık-ortalamalı Causal Self-Attention + Gradient × Input Gömme Duyarlılığı (Saliency)",
        },
        "test_questions": questions,
        "bilstm_attention": bilstm_xai,
        "gpt2_full_xai": full_xai,
        "gpt2_lora_xai": lora_xai,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/xai_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("✔ XAI analiz özeti kaydedildi: results/xai_summary.json")
    return out


if __name__ == "__main__":
    run_explainability()
