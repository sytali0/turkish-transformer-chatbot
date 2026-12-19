"""
Ablasyon Çalışması Modülü (Tek Bileşen Çıkarma Deneyleri).
Tüm ablasyonlar `data/train.csv` (10k tabakalı alt küme) üzerinde eğitilip `data/val.csv` üzerinde ölçülür.

Grup A — Seq2Seq Bi-LSTM Mimarisi Ablasyonu (`max_len=96`, Beam=2 decoding):
  1. Full Bi-LSTM (Bidirectional=True, Bahdanau Attention=True, Dropout=0.2)
  2. Without Attention (Bidirectional=True, Attention=False, Dropout=0.2)
  3. Without Dropout (Bidirectional=True, Attention=True, Dropout=0.0)
  4. Unidirectional + No Attention (Bidirectional=False, Attention=False, Dropout=0.2)

Grup B — Turkish-GPT-2 / LoRA Tasarım Ablasyonu (`max_len=128`, Beam=2 decoding):
  1. Zero-Shot Pretrained GPT-2 (İnce ayarsız temel ağırlıklar)
  2. LoRA Full (Prompt Masking -100 + c_attn + c_proj + Trainable EOS)
  3. LoRA Frozen EOS (train_new_tokens=False -> EOS düzeltmesinin etkisini doğrudan ölçer)
  4. LoRA Without Prompt Masking (Tüm dizi üzerinde loss, yanıt-odaklı val değerlendirmesi)
  5. LoRA c_attn Only (c_proj çıkarılmış hali)
"""

from __future__ import annotations

import json
import os

import pandas as pd
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.dataset import TurkishGPT2DialogueDataset, collate_gpt2_dynamic
from src.evaluate import select_stratified_subset
from src.model import DEFAULT_GPT2_MODEL, generate_gpt2_reply
from src.train import evaluate_gpt2_nll, train_bilstm_model, train_gpt2_model
from src.utils import (
    DEFAULT_SEED,
    compute_generation_metrics,
    configure_utf8_stdio,
    get_hardware_info,
    set_seed,
)


def _eval_bilstm_val_gen(model, bpe_tok, queries, refs, device, max_len=96) -> dict:
    bos_id = bpe_tok.token_to_id("[BOS]")
    eos_id = bpe_tok.token_to_id("[EOS]")
    hyps = []
    for q in queries:
        enc_ids = [bos_id] + bpe_tok.encode(q).ids[: max_len - 2] + [eos_id]
        rep, _, _, _, _ = model.generate_reply(
            enc_ids,
            bpe_tok,
            max_len=48,
            min_len=5,
            num_beams=2,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            device=device,
        )
        hyps.append(rep)
    return compute_generation_metrics(refs, hyps)


def _eval_gpt2_val_gen(model, tok, queries, refs, device) -> dict:
    hyps = []
    for q in queries:
        rep, _ = generate_gpt2_reply(model, tok, q, device, max_new_tokens=48, min_new_tokens=5, num_beams=2)
        hyps.append(rep)
    return compute_generation_metrics(refs, hyps)


def run_ablation_study(
    bilstm_epochs: int = 4,
    gpt2_epochs: int = 3,
    bilstm_max_len: int = 96,
    gpt2_max_len: int = 128,
    train_subset_size: int = 10000,
    val_gen_samples: int = 150,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Bi-LSTM mimari ablasyonu ve GPT-2/LoRA tasarım ablasyonunu (FrozenEOS dahil) çalıştırır."""
    configure_utf8_stdio()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = get_hardware_info()

    val_df = pd.read_csv("data/val.csv")
    val_sub = select_stratified_subset(val_df, n=val_gen_samples, seed=seed)
    val_queries = val_sub["girdi"].astype(str).tolist()
    val_refs = val_sub["yanit"].astype(str).tolist()
    bpe_tok = Tokenizer.from_file("tokenizer/turkish_bpe_12k.json")

    os.makedirs("results", exist_ok=True)
    ab_path = "results/ablation_results.json"
    bilstm_results: list[dict] = []
    gpt2_results: list[dict] = []

    def _save_ablation():
        payload = {
            "study_design": (
                f"One-Component-At-A-Time Ablation Study "
                f"(Stratified Train Subset={train_subset_size:,}, Full Val NLL + {val_gen_samples} Gen)"
            ),
            "hardware": hw,
            "train_subset_size": train_subset_size,
            "bilstm_epochs": bilstm_epochs,
            "gpt2_epochs": gpt2_epochs,
            "bilstm_max_len": bilstm_max_len,
            "gpt2_max_len": gpt2_max_len,
            "seed": seed,
            "group_a_bilstm": bilstm_results,
            "group_b_gpt2_lora": gpt2_results,
        }
        with open(ab_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return payload

    # -------------------------------------------------------------------------
    # GRUP A: Seq2Seq Bi-LSTM Mimarisi Ablasyonu
    # -------------------------------------------------------------------------
    bilstm_variants = [
        {"id": "BiLSTM_Full", "label": "Full Bi-LSTM (BiDir ✓, Attention ✓, Drop 0.2 ✓)", "bidir": True, "attn": True, "drop": 0.2},
        {"id": "BiLSTM_NoAttn", "label": "Without Attention (BiDir ✓, Attention ✗, Drop 0.2 ✓)", "bidir": True, "attn": False, "drop": 0.2},
        {"id": "BiLSTM_NoDrop", "label": "Without Dropout (BiDir ✓, Attention ✓, Drop 0.0 ✗)", "bidir": True, "attn": True, "drop": 0.0},
        {"id": "LSTM_Uni_NoAttn", "label": "Unidirectional, No Attn (BiDir ✗, Attention ✗, Drop 0.2 ✓)", "bidir": False, "attn": False, "drop": 0.2},
    ]
    for idx, cfg in enumerate(bilstm_variants, start=1):
        print(f"\n=== ABLASYON GRUP A [{idx}/{len(bilstm_variants)}]: {cfg['id']} ===")
        mod, res = train_bilstm_model(
            epochs=bilstm_epochs,
            patience=bilstm_epochs,
            batch_size=128,
            max_len=bilstm_max_len,
            lr=1.5e-3,
            dropout=cfg["drop"],
            bidirectional=cfg["bidir"],
            use_attention=cfg["attn"],
            train_subset_size=train_subset_size,
            seed=seed,
            save_ckpt=None,
            out_json=None,
        )
        gen = _eval_bilstm_val_gen(mod, bpe_tok, val_queries, val_refs, device, max_len=bilstm_max_len)
        bilstm_results.append({
            "ablation_id": cfg["id"],
            "label": cfg["label"],
            "bidirectional": cfg["bidir"],
            "use_attention": cfg["attn"],
            "dropout": cfg["drop"],
            "parameters": res["total_parameters"],
            "best_val_loss": res["best_val_loss"],
            "best_val_ppl": res["best_val_ppl"],
            "best_val_word_ppl": res["best_val_word_ppl"],
            "best_val_bpc": res["best_val_bpc"],
            "gen_gap": res["generalization_gap"],
            "train_time_sec": res["total_train_time_sec"],
            "val_gen_bleu1": gen["bleu1"],
            "val_gen_rougeL": gen["rougeL"],
            "val_gen_distinct2": gen["distinct2"],
            "val_gen_ends_with_punct_pct": gen["ends_with_punct_pct"],
        })
        _save_ablation()
        del mod
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # GRUP B: Transformer / LoRA Tasarım Ablasyonu (FrozenEOS dahil)
    # -------------------------------------------------------------------------
    print("\n=== ABLASYON GRUP B [1/5]: Zero-Shot Pretrained GPT-2 ===")
    zs_tok = AutoTokenizer.from_pretrained(DEFAULT_GPT2_MODEL)
    if zs_tok.pad_token is None:
        zs_tok.pad_token = zs_tok.eos_token
    zs_mod = AutoModelForCausalLM.from_pretrained(DEFAULT_GPT2_MODEL)
    if len(zs_tok) > zs_mod.config.vocab_size:
        zs_mod.resize_token_embeddings(len(zs_tok))
        zs_mod.config.vocab_size = len(zs_tok)
    zs_mod.config.pad_token_id = zs_tok.eos_token_id
    zs_mod = zs_mod.to(device)
    if device.type == "cuda":
        zs_mod = zs_mod.to(dtype=torch.float16)
    zs_mod.eval()
    val_ds = TurkishGPT2DialogueDataset("data/val.csv", zs_tok, max_len=gpt2_max_len, mask_prompt=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_gpt2_dynamic)
    zs_nll = evaluate_gpt2_nll(zs_mod, val_loader, device)
    zs_gen = _eval_gpt2_val_gen(zs_mod, zs_tok, val_queries, val_refs, device)
    gpt2_results.append({
        "ablation_id": "GPT2_ZeroShot",
        "label": "Zero-Shot Pretrained GPT-2 (İnce Ayar Yok)",
        "trainable_parameters": 0,
        "best_val_loss": zs_nll["loss"],
        "best_val_ppl": zs_nll["token_ppl"],
        "best_val_word_ppl": zs_nll["word_ppl"],
        "best_val_bpc": zs_nll["bpc"],
        "train_time_sec": 0.0,
        "val_gen_bleu1": zs_gen["bleu1"],
        "val_gen_rougeL": zs_gen["rougeL"],
        "val_gen_distinct2": zs_gen["distinct2"],
        "val_gen_ends_with_punct_pct": zs_gen["ends_with_punct_pct"],
        "val_gen_bigram_repeat_pct": zs_gen["bigram_repeat_rate_pct"],
    })
    _save_ablation()
    del zs_mod
    torch.cuda.empty_cache()

    # B2: LoRA Full (Exp0_Base aynı donanım ve parametrelerle mevcutsa yeniden kullan)
    reused_exp0 = None
    if os.path.exists("results/controlled_experiments.json"):
        with open("results/controlled_experiments.json", "r", encoding="utf-8") as f:
            ce = json.load(f)
        if ce.get("hardware", {}).get("gpu_name") == hw["gpu_name"]:
            for r in ce.get("runs", []):
                hp = r.get("hyperparams", {})
                if (
                    r.get("exp_id") == "Exp0_Base"
                    and hp.get("epochs") == gpt2_epochs
                    and hp.get("train_subset_size") == train_subset_size
                    and hp.get("max_len") == gpt2_max_len
                    and hp.get("train_new_tokens") is True
                ):
                    reused_exp0 = r
                    break

    if reused_exp0 is not None:
        print("=== ABLASYON GRUP B [2/5]: LoRA Full (Exp0_Base yeniden kullanılıyor) ===")
        gpt2_results.append({
            "ablation_id": "GPT2_LoRA_Full",
            "label": "LoRA Full (Mask -100 ✓, c_attn+c_proj ✓, Trainable EOS ✓)",
            "trainable_parameters": reused_exp0["trainable_parameters"],
            "best_val_loss": reused_exp0["best_val_loss"],
            "best_val_ppl": reused_exp0["best_val_ppl"],
            "best_val_word_ppl": reused_exp0["best_val_word_ppl"],
            "best_val_bpc": reused_exp0["best_val_bpc"],
            "train_time_sec": reused_exp0["train_time_sec"],
            "val_gen_bleu1": reused_exp0["val_gen_bleu1"],
            "val_gen_rougeL": reused_exp0["val_gen_rougeL"],
            "val_gen_distinct2": reused_exp0["val_gen_distinct2"],
            "val_gen_ends_with_punct_pct": reused_exp0.get("val_gen_ends_with_punct_pct"),
            "val_gen_bigram_repeat_pct": reused_exp0.get("val_gen_bigram_repeat_pct"),
        })
        _save_ablation()
    else:
        print("=== ABLASYON GRUP B [2/5]: LoRA Full ===")
        mod, tok, res = train_gpt2_model(
            mode="lora", epochs=gpt2_epochs, patience=gpt2_epochs, batch_size=16, grad_accum_steps=2,
            max_len=gpt2_max_len, lr=2e-4, lora_r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=("c_attn", "c_proj"), mask_prompt=True, train_new_tokens=True,
            train_subset_size=train_subset_size, seed=seed,
        )
        merged = mod.merge_and_unload().to(device)
        if device.type == "cuda":
            merged = merged.to(dtype=torch.float16)
        gen = _eval_gpt2_val_gen(merged, tok, val_queries, val_refs, device)
        gpt2_results.append({
            "ablation_id": "GPT2_LoRA_Full",
            "label": "LoRA Full (Mask -100 ✓, c_attn+c_proj ✓, Trainable EOS ✓)",
            "trainable_parameters": res["trainable_parameters"],
            "best_val_loss": res["best_val_loss"],
            "best_val_ppl": res["best_val_ppl"],
            "best_val_word_ppl": res["best_val_word_ppl"],
            "best_val_bpc": res["best_val_bpc"],
            "train_time_sec": res["total_train_time_sec"],
            "val_gen_bleu1": gen["bleu1"],
            "val_gen_rougeL": gen["rougeL"],
            "val_gen_distinct2": gen["distinct2"],
            "val_gen_ends_with_punct_pct": gen["ends_with_punct_pct"],
            "val_gen_bigram_repeat_pct": gen["bigram_repeat_rate_pct"],
        })
        _save_ablation()
        del merged, mod
        torch.cuda.empty_cache()

    lora_ablations = [
        ("GPT2_LoRA_FrozenEOS", "Frozen EOS (Mask -100 ✓, c_attn+c_proj ✓, EOS Dondurulmuş ✗)", True, ("c_attn", "c_proj"), False),
        ("GPT2_LoRA_NoPromptMask", "Without Prompt Masking (Mask -100 ✗, c_attn+c_proj ✓, EOS ✓)", False, ("c_attn", "c_proj"), True),
        ("GPT2_LoRA_AttnOnly", "Without c_proj (Mask -100 ✓, Sadece c_attn, EOS ✓)", True, ("c_attn",), True),
    ]
    for idx, (aid, alabel, m_prompt, t_mods, t_eos) in enumerate(lora_ablations, start=3):
        print(f"\n=== ABLASYON GRUP B [{idx}/5]: {aid} ===")
        mod, tok, res = train_gpt2_model(
            mode="lora",
            epochs=gpt2_epochs,
            patience=gpt2_epochs,
            batch_size=16,
            grad_accum_steps=2,
            max_len=gpt2_max_len,
            lr=2e-4,
            lora_r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=t_mods,
            mask_prompt=m_prompt,
            train_new_tokens=t_eos,
            train_subset_size=train_subset_size,
            seed=seed,
        )
        merged = mod.merge_and_unload().to(device)
        if device.type == "cuda":
            merged = merged.to(dtype=torch.float16)
        gen = _eval_gpt2_val_gen(merged, tok, val_queries, val_refs, device)
        gpt2_results.append({
            "ablation_id": aid,
            "label": alabel,
            "trainable_parameters": res["trainable_parameters"],
            "best_val_loss": res["best_val_loss"],
            "best_val_ppl": res["best_val_ppl"],
            "best_val_word_ppl": res["best_val_word_ppl"],
            "best_val_bpc": res["best_val_bpc"],
            "train_time_sec": res["total_train_time_sec"],
            "val_gen_bleu1": gen["bleu1"],
            "val_gen_rougeL": gen["rougeL"],
            "val_gen_distinct2": gen["distinct2"],
            "val_gen_ends_with_punct_pct": gen["ends_with_punct_pct"],
            "val_gen_bigram_repeat_pct": gen["bigram_repeat_rate_pct"],
        })
        _save_ablation()
        del merged, mod
        torch.cuda.empty_cache()

    out = _save_ablation()
    print("\n✔ Ablasyon sonuçları kaydedildi: results/ablation_results.json")
    return out


if __name__ == "__main__":
    run_ablation_study()
