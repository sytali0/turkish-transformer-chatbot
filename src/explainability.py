"""
Açıklanabilir Yapay Zeka (XAI / Interpretability) Modülü.
1. Seq2Seq Bi-LSTM Bahdanau Cross-Attention Hizalama Matrisleri
2. Full FT ve LoRA Turkish-GPT-2 Son Katman Self-Attention ve Gradient × Input Saliency Skorları

Düzeltmeler (v2):
  - Bağlamı kopuk anaforik cümleler elenerek farklı alanlardan 6 özgün test sorusu incelenir.
  - Token bazlı matrislerin yanı sıra içerik-token vs. noktalama/durak odak oranı özetlenir.
"""

from __future__ import annotations

import json
import os
import string

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.model import DEFAULT_GPT2_MODEL, Seq2SeqBiLSTM, generate_gpt2_reply
from src.utils import (
    DEFAULT_SEED,
    PROMPT_TEMPLATE,
    configure_utf8_stdio,
    is_anaphoric_start,
    set_seed,
)

_PUNCT_SET = set(string.punctuation + "“”’‘…")


def _is_content_token(tok_str: str) -> bool:
    s = tok_str.strip()
    return len(s) >= 2 and any(c.isalpha() for c in s) and s not in _PUNCT_SET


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
            base.config.vocab_size = len(tok)
        base.config.pad_token_id = tok.eos_token_id
        model = PeftModel.from_pretrained(base, model_path).merge_and_unload().to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, attn_implementation="eager")
        if len(tok) > model.config.vocab_size:
            model.resize_token_embeddings(len(tok))
            model.config.vocab_size = len(tok)
        model.config.pad_token_id = tok.eos_token_id
        model = model.to(device)
    model.eval()

    prompt_str = PROMPT_TEMPLATE.format(girdi=question.strip())
    reply_text, _ = generate_gpt2_reply(model, tok, question, device, max_new_tokens=32, min_new_tokens=5, num_beams=2)

    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    reply_ids = tok.encode(reply_text, add_special_tokens=False)[:18]
    if not reply_ids:
        reply_ids = [tok.eos_token_id]

    full_ids = torch.tensor([prompt_ids + reply_ids], dtype=torch.long, device=device)
    p_len = len(prompt_ids)

    with torch.no_grad():
        out = model(input_ids=full_ids, output_attentions=True)
        last_attn = out.attentions[-1][0].mean(dim=0)
        cross_attn = last_attn[p_len:, :p_len].detach().cpu().numpy()

    prefix_len = len(tok.encode("Kullanıcı: ", add_special_tokens=False))
    suffix_len = len(tok.encode("\nAsistan: ", add_special_tokens=False))
    q_start = min(prefix_len, p_len - 1)
    q_end = max(q_start + 1, p_len - suffix_len)

    model.zero_grad(set_to_none=True)
    embed_layer = model.get_input_embeddings()
    inputs_embeds = embed_layer(full_ids).detach().requires_grad_(True)
    out_grad = model(inputs_embeds=inputs_embeds)
    logits = out_grad.logits[0]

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

    content_mask = np.array([1.0 if _is_content_token(t) else 0.0 for t in q_tokens], dtype=np.float64)
    content_saliency_share = float((saliency_norm * content_mask).sum())
    content_attn_share = float((q_attn_norm * content_mask).sum())

    top_sal_idx = np.argsort(saliency_norm)[::-1][:4]
    top_evidence = [
        {
            "token": q_tokens[i].strip() or q_tokens[i],
            "saliency": round(float(saliency_norm[i]), 4),
            "attention": round(float(q_attn_norm[i]), 4),
        }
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
        "content_saliency_share": round(content_saliency_share, 4),
        "content_attention_share": round(content_attn_share, 4),
        "top_evidence_tokens": top_evidence,
    }


def _extract_bilstm_xai(questions: list[str], device: torch.device) -> list[dict]:
    bpe_tok = Tokenizer.from_file("tokenizer/turkish_bpe_12k.json")
    pad_id = bpe_tok.token_to_id("[PAD]")
    bos_id = bpe_tok.token_to_id("[BOS]")
    eos_id = bpe_tok.token_to_id("[EOS]")

    with open("results/bilstm_train_history.json", "r", encoding="utf-8") as f:
        cfg = json.load(f).get("config", {})
    max_len = int(cfg.get("max_len", 96))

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
    model.load_state_dict(
        torch.load("checkpoints/baseline_seq2seq_lstm.pt", map_location=device, weights_only=True)
    )
    model.eval()

    results = []
    for q in questions:
        enc_ids = [bos_id] + bpe_tok.encode(q).ids[: max_len - 2] + [eos_id]
        reply, _, attn_mat, src_toks, gen_toks = model.generate_reply(
            enc_ids, bpe_tok, max_len=32, min_len=5, num_beams=2, device=device
        )

        if attn_mat is not None and len(src_toks) > 2:
            attn_inner = attn_mat[:, 1:-1]
            src_inner = _decode_bpe_tokens(bpe_tok, src_toks[1:-1])
        else:
            attn_inner = np.zeros((max(1, len(gen_toks)), max(1, len(src_toks))))
            src_inner = _decode_bpe_tokens(bpe_tok, src_toks)

        gen_clean = _decode_bpe_tokens(bpe_tok, gen_toks)
        mean_src_attn = attn_inner.mean(axis=0)
        mean_src_attn = mean_src_attn / max(1e-9, float(mean_src_attn.sum()))
        content_mask = np.array([1.0 if _is_content_token(t) else 0.0 for t in src_inner], dtype=np.float64)
        content_attn_share = float((mean_src_attn * content_mask).sum())
        top_idx = np.argsort(mean_src_attn)[::-1][:4]

        results.append({
            "question": q,
            "generated_reply": reply,
            "source_tokens": src_inner,
            "generated_tokens": gen_clean,
            "bahdanau_attention_matrix": np.round(attn_inner, 4).tolist(),
            "mean_source_attention": np.round(mean_src_attn, 4).tolist(),
            "content_attention_share": round(content_attn_share, 4),
            "top_attended_tokens": [
                {"token": src_inner[i], "weight": round(float(mean_src_attn[i]), 4)} for i in top_idx
            ],
        })

    del model
    torch.cuda.empty_cache()
    return results


def _select_self_contained_questions(test_df: pd.DataFrame, max_questions: int = 6) -> list[dict]:
    preferred_sources = [
        "customer_service_dialogues",
        "ba2han_turkish_chat",
        "cisimcik_turkish_chat",
        "odmow_turkish_dialogues",
        "3nesdeniz_daily_dialogues",
        "kilicai_multi_turn_dialogue",
    ]
    selected: list[dict] = []
    seen_q: set[str] = set()

    for src in preferred_sources:
        if len(selected) >= max_questions:
            break
        sub = test_df[test_df["kaynak"] == src]
        for _, row in sub.iterrows():
            q = str(row["girdi"]).strip()
            if q in seen_q:
                continue
            wc = len(q.split())
            if 6 <= wc <= 16 and not is_anaphoric_start(q) and ("?" in q or q.endswith(".")):
                selected.append({"question": q, "kaynak": src})
                seen_q.add(q)
                break

    if len(selected) < max_questions:
        for _, row in test_df.iterrows():
            if len(selected) >= max_questions:
                break
            q = str(row["girdi"]).strip()
            if q in seen_q or is_anaphoric_start(q):
                continue
            if 6 <= len(q.split()) <= 16:
                selected.append({"question": q, "kaynak": str(row.get("kaynak", "unknown"))})
                seen_q.add(q)
    return selected


def run_explainability(seed: int = DEFAULT_SEED, num_questions: int = 6) -> dict:
    """Test kümesinden seçilen 6 bağlamı tam soru üzerinde Bi-LSTM ve GPT-2 XAI analizini çalıştırır."""
    configure_utf8_stdio()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_df = pd.read_csv("data/test.csv")
    picked = _select_self_contained_questions(test_df, max_questions=num_questions)
    questions = [p["question"] for p in picked]
    for i, p in enumerate(picked, start=1):
        print(f"[XAI] Örnek {i} ({p['kaynak']}): {p['question']}")

    bilstm_xai = _extract_bilstm_xai(questions, device)
    full_xai = [_extract_gpt2_xai("checkpoints/finetuned_gpt2_turkish", False, q, device) for q in questions]
    lora_xai = [_extract_gpt2_xai("checkpoints/lora_gpt2_turkish", True, q, device) for q in questions]

    aggregate = {
        "num_questions": len(questions),
        "bilstm_mean_content_attention_share": round(
            float(np.mean([x["content_attention_share"] for x in bilstm_xai])), 4
        ),
        "gpt2_full_mean_content_attention_share": round(
            float(np.mean([x["content_attention_share"] for x in full_xai])), 4
        ),
        "gpt2_full_mean_content_saliency_share": round(
            float(np.mean([x["content_saliency_share"] for x in full_xai])), 4
        ),
        "gpt2_lora_mean_content_attention_share": round(
            float(np.mean([x["content_attention_share"] for x in lora_xai])), 4
        ),
        "gpt2_lora_mean_content_saliency_share": round(
            float(np.mean([x["content_saliency_share"] for x in lora_xai])), 4
        ),
    }

    out = {
        "methodology": {
            "bilstm": "Bahdanau Additive Cross-Attention (alpha_{tj}) ağırlık matrisi",
            "gpt2": "Son katman başlık-ortalamalı Causal Self-Attention + Gradient × Input Gömme Duyarlılığı (Saliency)",
        },
        "test_questions": questions,
        "question_sources": [p["kaynak"] for p in picked],
        "aggregate_focus": aggregate,
        "bilstm_attention": bilstm_xai,
        "gpt2_full_xai": full_xai,
        "gpt2_lora_xai": lora_xai,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/xai_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"✔ XAI analiz özeti kaydedildi ({len(questions)} örnek): results/xai_summary.json")
    return out


if __name__ == "__main__":
    run_explainability()
