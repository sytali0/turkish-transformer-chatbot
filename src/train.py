"""
Tüm Modellerin Tam Veri Kümesi Üzerinde Eğitimi:
  - tfidf     : Klasik TF-IDF + Kosinüs Benzerliği Baseline
  - bilstm    : 2-Katmanlı Seq2Seq Bi-LSTM + Bahdanau Attention (Sıfırdan, max_len=96)
  - gpt2_full : Full Fine-Tuned Turkish-GPT-2 (~124.4M, max_len=128)
  - gpt2_lora : LoRA / PEFT Turkish-GPT-2 (max_len=128, eğitilebilir EOS token, kontrollü deney kazananı)

Düzeltmeler (v2):
  - `generalization_gap` tüm sinir ağı modellerinde özdeş eval koşullarında hesaplanır
    (Bi-LSTM: model.eval() + teacher_forcing=1.0; GPT-2: model.eval() + eval_labels).
  - LoRA eğitiminde yeni eklenen `<|endoftext|>` belirteci `trainable_token_indices` ile eğitilir.
  - `gpt2_lora` varsa `results/controlled_experiments.json` dosyasındaki en iyi hiperparametreleri otomatik alır.
  - Donanım (GPU/VRAM) meta verisi her eğitim geçmişi JSON dosyasına kaydedilir.

Not: Bu modül YALNIZCA `data/train.csv` ve `data/val.csv` kullanır; `data/test.csv` kesinlikle okunmaz.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from typing import Optional

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from src.dataset import (
    TurkishBiLSTMDataset,
    TurkishGPT2DialogueDataset,
    collate_gpt2_dynamic,
    get_bilstm_loaders,
    get_gpt2_loaders,
)
from src.model import DEFAULT_GPT2_MODEL, Seq2SeqBiLSTM, TFIDFRetrievalChatbot, create_lora_gpt2
from src.utils import (
    DEFAULT_SEED,
    compute_nll_metrics,
    configure_utf8_stdio,
    get_env_info,
    get_hardware_info,
    set_seed,
)


def _amp_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _load_best_controlled_lora_hp(path: str = "results/controlled_experiments.json") -> dict:
    """Kontrollü deneylerde en iyi Val Loss'u veren LoRA hiperparametrelerini okur."""
    defaults = {"lr": 5e-4, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05}
    if not os.path.exists(path):
        return defaults
    try:
        with open(path, "r", encoding="utf-8") as f:
            ce = json.load(f)
        if "best_hyperparams" in ce:
            bh = ce["best_hyperparams"]
            return {
                "lr": float(bh.get("lr", defaults["lr"])),
                "lora_r": int(bh.get("lora_r", defaults["lora_r"])),
                "lora_alpha": int(bh.get("lora_alpha", defaults["lora_alpha"])),
                "lora_dropout": float(bh.get("lora_dropout", defaults["lora_dropout"])),
                "selected_from": ce.get("best_exp_id"),
            }
        runs = ce.get("runs", [])
        if runs:
            best = min(runs, key=lambda r: (r["best_val_loss"], -r.get("val_gen_rougeL", 0.0)))
            hp = best.get("hyperparams", {})
            return {
                "lr": float(hp.get("lr", defaults["lr"])),
                "lora_r": int(hp.get("lora_r", defaults["lora_r"])),
                "lora_alpha": int(hp.get("lora_alpha", defaults["lora_alpha"])),
                "lora_dropout": float(hp.get("lora_dropout", defaults["lora_dropout"])),
                "selected_from": best.get("exp_id"),
            }
    except Exception:
        pass
    return defaults


def train_tfidf_baseline(
    train_csv: str = "data/train.csv",
    save_path: str = "checkpoints/tfidf_baseline.pkl",
    out_json: str = "results/tfidf_train_summary.json",
) -> dict:
    """Klasik TF-IDF + Kosinüs Benzerliği modelini eğitim çiftleri üzerinde indeksler."""
    df = pd.read_csv(train_csv)
    model = TFIDFRetrievalChatbot(max_features=50000)
    fit_sec = model.fit(df["girdi"].astype(str).tolist(), df["yanit"].astype(str).tolist())
    model.save(save_path)

    summary = {
        "model_key": "tfidf",
        "model_name": "Klasik Baseline: TF-IDF + Kosinüs Benzerliği (Retrieval)",
        "hardware": get_hardware_info(),
        "train_samples": len(df),
        "vocab_features": len(model.vectorizer.vocabulary_),
        "fit_time_sec": fit_sec,
        "checkpoint": save_path,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[TF-IDF] Tamamlandı | Özellik sayısı: {summary['vocab_features']:,} | Süre: {fit_sec}s")
    return summary


def evaluate_bilstm_nll(model: Seq2SeqBiLSTM, loader, device: torch.device, pad_id: int) -> dict:
    """Bi-LSTM modelinin val/test NLL, Token-PPL, Word-PPL ve BPC metriklerini teacher_forcing=1.0 ile hesaplar."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    total_words = 0
    total_chars = 0
    amp_dt = _amp_dtype()

    with torch.no_grad():
        for batch in loader:
            src = batch["encoder_input"].to(device, non_blocking=True)
            trg_in = batch["decoder_input"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
                outputs = model(src, trg_in, teacher_forcing_ratio=1.0)
                nll = F.cross_entropy(
                    outputs.reshape(-1, model.vocab_size),
                    target.reshape(-1),
                    ignore_index=pad_id,
                    reduction="sum",
                )
            total_nll += float(nll.item())
            total_tokens += int((target != pad_id).sum().item())
            total_words += int(batch["target_words"].sum().item())
            total_chars += int(batch["target_chars"].sum().item())

    return compute_nll_metrics(total_nll, total_tokens, total_words, total_chars)


def train_bilstm_model(
    train_csv: str = "data/train.csv",
    val_csv: str = "data/val.csv",
    tokenizer_file: str = "tokenizer/turkish_bpe_12k.json",
    epochs: int = 10,
    patience: int = 2,
    batch_size: int = 128,
    max_len: int = 96,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.2,
    embed_dim: int = 256,
    hidden_dim: int = 256,
    num_layers: int = 2,
    bidirectional: bool = True,
    use_attention: bool = True,
    train_subset_size: Optional[int] = None,
    seed: int = DEFAULT_SEED,
    save_ckpt: Optional[str] = "checkpoints/baseline_seq2seq_lstm.pt",
    out_json: Optional[str] = "results/bilstm_train_history.json",
) -> tuple[Seq2SeqBiLSTM, dict]:
    """Seq2Seq (Bi-)LSTM modelini erken durdurma ve elma-elma generalization_gap ölçümüyle eğitir."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = _amp_dtype()
    use_scaler = device.type == "cuda" and amp_dt == torch.float16

    tokenizer = Tokenizer.from_file(tokenizer_file)
    vocab_size = tokenizer.get_vocab_size()
    pad_id = tokenizer.token_to_id("[PAD]")
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    train_loader, val_loader = get_bilstm_loaders(
        train_csv=train_csv,
        val_csv=val_csv,
        tokenizer_file=tokenizer_file,
        batch_size=batch_size,
        max_len=max_len,
        train_subset_size=train_subset_size,
        seed=seed,
    )

    model = Seq2SeqBiLSTM(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        bidirectional=bidirectional,
        use_attention=use_attention,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_ppl": [],
        "val_ppl": [],
        "val_word_ppl": [],
        "val_bpc": [],
        "epoch_time_sec": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_train_nll = 0.0
        total_train_tokens = 0
        tf_ratio = max(0.35, 0.80 - (epoch - 1) * 0.06)

        for batch in train_loader:
            src = batch["encoder_input"].to(device, non_blocking=True)
            trg_in = batch["decoder_input"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
                outputs = model(src, trg_in, teacher_forcing_ratio=tf_ratio)
                loss = F.cross_entropy(
                    outputs.reshape(-1, vocab_size),
                    target.reshape(-1),
                    ignore_index=pad_id,
                    reduction="mean",
                )

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            n_tok = int((target != pad_id).sum().item())
            total_train_nll += float(loss.item()) * n_tok
            total_train_tokens += n_tok

        scheduler.step()
        avg_train_loss = total_train_nll / max(1, total_train_tokens)
        train_ppl = math.exp(min(avg_train_loss, 20.0))

        val_stats = evaluate_bilstm_nll(model, val_loader, device, pad_id)
        elapsed = time.time() - t0

        history["epoch"].append(epoch)
        history["train_loss"].append(round(avg_train_loss, 4))
        history["val_loss"].append(val_stats["loss"])
        history["train_ppl"].append(round(train_ppl, 2))
        history["val_ppl"].append(val_stats["token_ppl"])
        history["val_word_ppl"].append(val_stats["word_ppl"])
        history["val_bpc"].append(val_stats["bpc"])
        history["epoch_time_sec"].append(round(elapsed, 1))

        print(
            f"[Bi-LSTM] Epoch {epoch}/{epochs} ({elapsed:.1f}s) | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_stats['loss']:.4f} "
            f"(Token PPL: {val_stats['token_ppl']:.2f} | Word PPL: {val_stats['word_ppl']:.2f})"
        )

        if val_stats["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_stats["loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[Bi-LSTM] Erken durdurma tetiklendi (En iyi epoch: {best_epoch}).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    if save_ckpt:
        os.makedirs(os.path.dirname(save_ckpt), exist_ok=True)
        torch.save(model.state_dict(), save_ckpt)

    # Adil generalization_gap: val ile özdeş eval koşullarında (dropout=off, TF=1.0)
    eval_sub_n = min(5000, len(train_loader.dataset))
    train_eval_ds = TurkishBiLSTMDataset(
        train_csv, tokenizer_file=tokenizer_file, max_len=max_len, subset_size=eval_sub_n, seed=seed
    )
    train_eval_loader = DataLoader(train_eval_ds, batch_size=batch_size, shuffle=False)
    train_eval_stats = evaluate_bilstm_nll(model, train_eval_loader, device, pad_id)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0
    )
    best_idx = best_epoch - 1
    result = {
        "model_key": "bilstm",
        "model_name": "DL Baseline: 2-Layer Seq2Seq Bi-LSTM + Bahdanau Attention",
        "hardware": get_hardware_info(),
        "config": {
            "bidirectional": bidirectional,
            "use_attention": use_attention,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "max_len": max_len,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
            "train_samples_used": len(train_loader.dataset),
            "seed": seed,
        },
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "trainable_percentage": 100.0,
        "peak_vram_mb": peak_vram_mb,
        "total_train_time_sec": round(sum(history["epoch_time_sec"]), 1),
        "best_epoch": best_epoch,
        "best_val_loss": history["val_loss"][best_idx],
        "best_val_ppl": history["val_ppl"][best_idx],
        "best_val_word_ppl": history["val_word_ppl"][best_idx],
        "best_val_bpc": history["val_bpc"][best_idx],
        "raw_train_loss": history["train_loss"][best_idx],
        "train_eval_loss": train_eval_stats["loss"],
        "generalization_gap": round(history["val_loss"][best_idx] - train_eval_stats["loss"], 4),
        "training_history": history,
    }

    if out_json:
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    return model, result


def evaluate_gpt2_nll(model, loader, device: torch.device) -> dict:
    """GPT-2 modelinin yanıt-odaklı (eval_labels) NLL, Token-PPL, Word-PPL ve BPC metriklerini hesaplar."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    total_words = 0
    total_chars = 0
    amp_dt = _amp_dtype()

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            eval_labels = batch["eval_labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = eval_labels[:, 1:].contiguous()
                nll = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )

            total_nll += float(nll.item())
            total_tokens += int((shift_labels != -100).sum().item())
            total_words += int(batch["target_words"].sum().item())
            total_chars += int(batch["target_chars"].sum().item())

    return compute_nll_metrics(total_nll, total_tokens, total_words, total_chars)


def train_gpt2_model(
    mode: str = "lora",
    model_name: str = DEFAULT_GPT2_MODEL,
    train_csv: str = "data/train.csv",
    val_csv: str = "data/val.csv",
    epochs: int = 6,
    patience: int = 2,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    max_len: int = 128,
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: tuple[str, ...] = ("c_attn", "c_proj"),
    mask_prompt: bool = True,
    train_new_tokens: bool = True,
    train_subset_size: Optional[int] = None,
    seed: int = DEFAULT_SEED,
    save_dir: Optional[str] = None,
    out_json: Optional[str] = None,
) -> tuple[object, object, dict]:
    """Turkish-GPT-2 modelini Full Fine-Tuning veya LoRA/PEFT (eğitilebilir EOS ile) eğitir."""
    assert mode in ("full", "lora")
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = _amp_dtype()
    use_scaler = device.type == "cuda" and amp_dt == torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if mode == "lora":
        model = create_lora_gpt2(
            model_name=model_name,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            vocab_size=len(tokenizer),
            train_new_tokens=train_new_tokens,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name)
        if len(tokenizer) > model.config.vocab_size:
            model.resize_token_embeddings(len(tokenizer))
            model.config.vocab_size = len(tokenizer)
        model.config.pad_token_id = tokenizer.eos_token_id

    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = round((trainable_params / total_params) * 100.0, 2)

    train_loader, val_loader = get_gpt2_loaders(
        tokenizer=tokenizer,
        train_csv=train_csv,
        val_csv=val_csv,
        batch_size=batch_size,
        max_len=max_len,
        mask_prompt=mask_prompt,
        train_subset_size=train_subset_size,
        seed=seed,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)
    total_steps = epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.1)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_ppl": [],
        "val_ppl": [],
        "val_word_ppl": [],
        "val_bpc": [],
        "epoch_time_sec": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    tag = "GPT2-LoRA" if mode == "lora" else "GPT2-Full"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_train_nll = 0.0
        total_train_tokens = 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        has_grad = False

        for step_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                n_tok = int((shift_labels != -100).sum().item())
                if n_tok == 0:
                    continue
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="mean",
                )

            loss_scaled = loss / grad_accum_steps
            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            has_grad = True

            total_train_nll += float(loss.item()) * n_tok
            total_train_tokens += n_tok

            if has_grad and (((step_idx + 1) % grad_accum_steps == 0) or ((step_idx + 1) == n_batches)):
                if use_scaler:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                has_grad = False

        avg_train_loss = total_train_nll / max(1, total_train_tokens)
        train_ppl = math.exp(min(avg_train_loss, 20.0))

        val_stats = evaluate_gpt2_nll(model, val_loader, device)
        elapsed = time.time() - t0

        history["epoch"].append(epoch)
        history["train_loss"].append(round(avg_train_loss, 4))
        history["val_loss"].append(val_stats["loss"])
        history["train_ppl"].append(round(train_ppl, 2))
        history["val_ppl"].append(val_stats["token_ppl"])
        history["val_word_ppl"].append(val_stats["word_ppl"])
        history["val_bpc"].append(val_stats["bpc"])
        history["epoch_time_sec"].append(round(elapsed, 1))

        print(
            f"[{tag}] Epoch {epoch}/{epochs} ({elapsed:.1f}s) | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_stats['loss']:.4f} "
            f"(Token PPL: {val_stats['token_ppl']:.2f} | Word PPL: {val_stats['word_ppl']:.2f})"
        )

        if val_stats["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_stats["loss"]
            best_epoch = epoch
            no_improve = 0
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                model.save_pretrained(save_dir)
                tokenizer.save_pretrained(save_dir)
            else:
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.named_parameters()
                    if v.requires_grad
                }
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{tag}] Erken durdurma tetiklendi (En iyi epoch: {best_epoch}).")
                break

    # En iyi checkpoint/ağırlıkları geri yükle (save_dir veya bellekteki snapshot)
    if save_dir:
        if mode == "lora":
            from peft import PeftModel
            del model
            torch.cuda.empty_cache()
            base_reload = AutoModelForCausalLM.from_pretrained(model_name)
            if len(tokenizer) > base_reload.config.vocab_size:
                base_reload.resize_token_embeddings(len(tokenizer))
                base_reload.config.vocab_size = len(tokenizer)
            base_reload.config.pad_token_id = tokenizer.eos_token_id
            model = PeftModel.from_pretrained(base_reload, save_dir).to(device)
        else:
            del model
            torch.cuda.empty_cache()
            model = AutoModelForCausalLM.from_pretrained(save_dir).to(device)
    elif best_state is not None:
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in best_state:
                    p.copy_(best_state[k].to(p.device))

    # Adil generalization_gap: val ile özdeş eval koşullarında (dropout=off, eval_labels)
    eval_sub_n = min(5000, len(train_loader.dataset))
    train_eval_ds = TurkishGPT2DialogueDataset(
        train_csv, tokenizer, max_len=max_len, mask_prompt=True, subset_size=eval_sub_n, seed=seed
    )
    train_eval_loader = DataLoader(
        train_eval_ds, batch_size=max(batch_size, 32), shuffle=False, collate_fn=collate_gpt2_dynamic
    )
    train_eval_stats = evaluate_gpt2_nll(model, train_eval_loader, device)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0
    )
    best_idx = best_epoch - 1
    result = {
        "model_key": "gpt2_lora" if mode == "lora" else "gpt2_full",
        "model_name": (
            f"Model 2: LoRA / PEFT Turkish-GPT-2 (r={lora_r}, alpha={lora_alpha})"
            if mode == "lora"
            else "Model 1: Full Fine-Tuned Turkish-GPT-2"
        ),
        "base_model": model_name,
        "hardware": get_hardware_info(),
        "config": {
            "mode": mode,
            "epochs_max": epochs,
            "patience": patience,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "effective_batch_size": batch_size * grad_accum_steps,
            "train_samples_used": len(train_loader.dataset),
            "max_len": max_len,
            "lr": lr,
            "weight_decay": weight_decay,
            "mask_prompt": mask_prompt,
            "train_new_tokens": train_new_tokens if mode == "lora" else None,
            "seed": seed,
            "lora_r": lora_r if mode == "lora" else None,
            "lora_alpha": lora_alpha if mode == "lora" else None,
            "lora_dropout": lora_dropout if mode == "lora" else None,
            "target_modules": list(target_modules) if mode == "lora" else None,
        },
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "trainable_percentage": trainable_pct,
        "peak_vram_mb": peak_vram_mb,
        "total_train_time_sec": round(sum(history["epoch_time_sec"]), 1),
        "best_epoch": best_epoch,
        "best_val_loss": history["val_loss"][best_idx],
        "best_val_ppl": history["val_ppl"][best_idx],
        "best_val_word_ppl": history["val_word_ppl"][best_idx],
        "best_val_bpc": history["val_bpc"][best_idx],
        "raw_train_loss": history["train_loss"][best_idx],
        "train_eval_loss": train_eval_stats["loss"],
        "generalization_gap": round(history["val_loss"][best_idx] - train_eval_stats["loss"], 4),
        "training_history": history,
    }

    if out_json:
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    return model, tokenizer, result


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Tüm chatbot modellerini eğitir (sadece Train + Val).")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "tfidf", "bilstm", "gpt2_full", "gpt2_lora"],
    )
    parser.add_argument(
        "--no-best-controlled",
        action="store_true",
        help="LoRA eğitiminde controlled_experiments.json kazananını kullanma.",
    )
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    with open("results/environment_info.json", "w", encoding="utf-8") as f:
        json.dump(get_env_info(DEFAULT_SEED), f, ensure_ascii=False, indent=2)

    if args.model in ("all", "tfidf"):
        train_tfidf_baseline()
    if args.model in ("all", "bilstm"):
        train_bilstm_model(max_len=96, epochs=10, patience=2)
        torch.cuda.empty_cache()
    if args.model in ("all", "gpt2_full"):
        train_gpt2_model(
            mode="full",
            epochs=5,
            patience=2,
            batch_size=16,
            grad_accum_steps=2,
            max_len=128,
            lr=5e-5,
            save_dir="checkpoints/finetuned_gpt2_turkish",
            out_json="results/gpt2_full_train_history.json",
        )
        torch.cuda.empty_cache()
    if args.model in ("all", "gpt2_lora"):
        if args.no_best_controlled:
            hp = {"lr": 2e-4, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05}
        else:
            hp = _load_best_controlled_lora_hp()
            print(f"[GPT2-LoRA] Seçilen hiperparametreler ({hp.get('selected_from', 'varsayılan')}): {hp}")
        train_gpt2_model(
            mode="lora",
            epochs=6,
            patience=2,
            batch_size=16,
            grad_accum_steps=2,
            max_len=128,
            lr=hp["lr"],
            lora_r=hp["lora_r"],
            lora_alpha=hp["lora_alpha"],
            lora_dropout=hp["lora_dropout"],
            train_new_tokens=True,
            save_dir="checkpoints/lora_gpt2_turkish",
            out_json="results/gpt2_lora_train_history.json",
        )
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
