"""
Kontrollü Deneysel Çalışma Modülü (Yönerge Bölüm 9 — 15 Puan).
Sabit tohum (seed=42) ve tek faktör değiştirme (OFAT) ilkesiyle 4 hiperparametrenin
Validation kümesi (`data/val.csv`) üzerindeki etkisini ölçer; `test.csv` kesinlikle kullanılmaz.

İncelenen 4 Faktör (LoRA Turkish-GPT-2, 3 Epoch bütçesi):
  1. Öğrenme Oranı (Learning Rate) : 5e-5 vs. 2e-4 (Base) vs. 1e-3
  2. LoRA Derecesi (Rank r)        : r=4 (alpha=8) vs. r=16 (Base) vs. r=32 (alpha=64)
  3. Düzenlileştirme (Dropout)     : 0.0 vs. 0.05 (Base) vs. 0.30
  4. Dizi Uzunluğu (max_len)       : 64 vs. 112 (Base) vs. 160
"""

from __future__ import annotations

import json
import os

import pandas as pd
import torch

from src.evaluate import select_stratified_subset
from src.model import generate_gpt2_reply
from src.train import train_gpt2_model
from src.utils import DEFAULT_SEED, compute_generation_metrics, configure_utf8_stdio, set_seed


def run_controlled_experiments(
    epochs: int = 2,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    train_subset_size: int = 10000,
    val_gen_samples: int = 100,
    seed: int = DEFAULT_SEED,
) -> dict:
    """4 kontrollü faktör altında 9 özgün deneyi çalıştırır ve sonuçları kaydeder."""
    configure_utf8_stdio()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_df = pd.read_csv("data/val.csv")
    val_sub = select_stratified_subset(val_df, n=val_gen_samples, seed=seed)
    val_queries = val_sub["girdi"].astype(str).tolist()
    val_refs = val_sub["yanit"].astype(str).tolist()

    specs = [
        {"exp_id": "Exp0_Base", "factor": "Baseline_Controlled", "label": "Base (lr=2e-4, r=16, drop=0.05, len=112)", "lr": 2e-4, "r": 16, "alpha": 32, "dropout": 0.05, "max_len": 112},
        {"exp_id": "Exp1a_LR_5e-5", "factor": "Learning Rate", "label": "lr=5e-5", "lr": 5e-5, "r": 16, "alpha": 32, "dropout": 0.05, "max_len": 112},
        {"exp_id": "Exp1b_LR_1e-3", "factor": "Learning Rate", "label": "lr=1e-3", "lr": 1e-3, "r": 16, "alpha": 32, "dropout": 0.05, "max_len": 112},
        {"exp_id": "Exp2a_Rank_4", "factor": "LoRA Rank (r)", "label": "r=4, alpha=8", "lr": 2e-4, "r": 4, "alpha": 8, "dropout": 0.05, "max_len": 112},
        {"exp_id": "Exp2b_Rank_32", "factor": "LoRA Rank (r)", "label": "r=32, alpha=64", "lr": 2e-4, "r": 32, "alpha": 64, "dropout": 0.05, "max_len": 112},
        {"exp_id": "Exp3a_Drop_0.0", "factor": "LoRA Dropout", "label": "dropout=0.0", "lr": 2e-4, "r": 16, "alpha": 32, "dropout": 0.0, "max_len": 112},
        {"exp_id": "Exp3b_Drop_0.3", "factor": "LoRA Dropout", "label": "dropout=0.3", "lr": 2e-4, "r": 16, "alpha": 32, "dropout": 0.3, "max_len": 112},
        {"exp_id": "Exp4a_Len_64", "factor": "Sequence Length", "label": "max_len=64", "lr": 2e-4, "r": 16, "alpha": 32, "dropout": 0.05, "max_len": 64},
        {"exp_id": "Exp4b_Len_160", "factor": "Sequence Length", "label": "max_len=160", "lr": 2e-4, "r": 16, "alpha": 32, "dropout": 0.05, "max_len": 160},
    ]

    out_path = "results/controlled_experiments.json"
    os.makedirs("results", exist_ok=True)
    runs = []
    done_ids = set()
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if prev.get("train_subset_size") == train_subset_size and prev.get("epochs_per_run") == epochs:
            runs = prev.get("runs", [])
            done_ids = {r["exp_id"] for r in runs}

    for idx, sp in enumerate(specs, start=1):
        if sp["exp_id"] in done_ids:
            print(f"\n=== KONTROLLÜ DENEY [{idx}/{len(specs)}]: {sp['exp_id']} (önbellekten atlanıyor) ===")
            continue
        print(f"\n=== KONTROLLÜ DENEY [{idx}/{len(specs)}]: {sp['exp_id']} ({sp['label']}) ===")
        model, tok, res = train_gpt2_model(
            mode="lora",
            epochs=epochs,
            patience=epochs,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            max_len=sp["max_len"],
            lr=sp["lr"],
            lora_r=sp["r"],
            lora_alpha=sp["alpha"],
            lora_dropout=sp["dropout"],
            train_subset_size=train_subset_size,
            seed=seed,
            save_dir=None,
            out_json=None,
        )

        # Hızlı çıktı kalitesi değerlendirmesi için ağırlıkları geçici birleştir
        merged = model.merge_and_unload().to(device)
        if device.type == "cuda":
            merged = merged.to(dtype=torch.float16)
        merged.eval()

        hyps = []
        for q in val_queries:
            rep, _ = generate_gpt2_reply(merged, tok, q, device, max_new_tokens=48, min_new_tokens=5, num_beams=2)
            hyps.append(rep)
        gen_metrics = compute_generation_metrics(val_refs, hyps)

        last_tr_loss = res["training_history"]["train_loss"][-1]
        best_val_loss = res["best_val_loss"]
        runs.append({
            "exp_id": sp["exp_id"],
            "factor": sp["factor"],
            "label": sp["label"],
            "hyperparams": {
                "lr": sp["lr"],
                "lora_r": sp["r"],
                "lora_alpha": sp["alpha"],
                "lora_dropout": sp["dropout"],
                "max_len": sp["max_len"],
                "epochs": epochs,
                "batch_size": batch_size,
                "grad_accum_steps": grad_accum_steps,
                "effective_batch_size": batch_size * grad_accum_steps,
                "train_subset_size": train_subset_size,
            },
            "trainable_parameters": res["trainable_parameters"],
            "trainable_percentage": res["trainable_percentage"],
            "final_train_loss": last_tr_loss,
            "best_val_loss": best_val_loss,
            "best_val_ppl": res["best_val_ppl"],
            "best_val_word_ppl": res["best_val_word_ppl"],
            "best_val_bpc": res["best_val_bpc"],
            "gen_gap": round(best_val_loss - last_tr_loss, 4),
            "train_time_sec": res["total_train_time_sec"],
            "peak_vram_mb": res["peak_vram_mb"],
            "val_gen_bleu1": gen_metrics["bleu1"],
            "val_gen_rougeL": gen_metrics["rougeL"],
            "val_gen_distinct2": gen_metrics["distinct2"],
            "history": res["training_history"],
        })
        out = {
            "study_design": "One-Factor-At-A-Time (OFAT) Controlled Study on LoRA Turkish-GPT-2",
            "train_subset_size": train_subset_size,
            "eval_split": "data/val.csv (5,000 NLL + 100 stratified generation)",
            "epochs_per_run": epochs,
            "seed": seed,
            "runs": runs,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        del merged, model
        torch.cuda.empty_cache()

    print("\n✔ Kontrollü deneyler kaydedildi: results/controlled_experiments.json")
    return out


if __name__ == "__main__":
    run_controlled_experiments()
