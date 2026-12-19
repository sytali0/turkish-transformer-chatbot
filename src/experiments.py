"""
Kontrollü Deneysel Çalışma Modülü (OFAT — Tek Faktör Değiştirme).
Sabit tohum (seed=42) ile 4 hiperparametrenin Validation kümesi (`data/val.csv`)
üzerindeki etkisini ölçer; `test.csv` kesinlikle kullanılmaz.

Düzeltmeler (v2):
  - Tüm koşular aynı donanım meta verisi (`hardware`) ile kaydedilir.
  - `train_new_tokens=True` (LoRA EOS düzeltmesi etkin) ve `max_len=128` tabanı.
  - En iyi hiperparametre seti `best_exp_id` / `best_hyperparams` olarak dışa aktarılır.
  - `--force` bayrağı ile önbellek atlanıp tek GPU üzerinde sıfırdan çalıştırılır.
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd
import torch

from src.evaluate import select_stratified_subset
from src.model import generate_gpt2_reply
from src.train import train_gpt2_model
from src.utils import (
    DEFAULT_SEED,
    compute_generation_metrics,
    configure_utf8_stdio,
    get_hardware_info,
    set_seed,
)


def run_controlled_experiments(
    epochs: int = 3,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    train_subset_size: int = 10000,
    val_gen_samples: int = 150,
    seed: int = DEFAULT_SEED,
    force: bool = False,
) -> dict:
    """4 kontrollü faktör altında 9 özgün deneyi çalıştırır ve sonuçları kaydeder."""
    configure_utf8_stdio()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = get_hardware_info()

    val_df = pd.read_csv("data/val.csv")
    val_sub = select_stratified_subset(val_df, n=val_gen_samples, seed=seed)
    val_queries = val_sub["girdi"].astype(str).tolist()
    val_refs = val_sub["yanit"].astype(str).tolist()

    specs = [
        {"exp_id": "Exp0_Base", "factor": "Baseline_Controlled", "label": "Base (lr=2e-4, r=16, drop=0.05, len=128)", "lr": 2e-4, "r": 16, "alpha": 32, "dropout": 0.05, "max_len": 128},
        {"exp_id": "Exp1a_LR_5e-5", "factor": "Learning Rate", "label": "lr=5e-5", "lr": 5e-5, "r": 16, "alpha": 32, "dropout": 0.05, "max_len": 128},
        {"exp_id": "Exp1b_LR_1e-3", "factor": "Learning Rate", "label": "lr=1e-3", "lr": 1e-3, "r": 16, "alpha": 32, "dropout": 0.05, "max_len": 128},
        {"exp_id": "Exp2a_Rank_4", "factor": "LoRA Rank (r)", "label": "r=4, alpha=8", "lr": 2e-4, "r": 4, "alpha": 8, "dropout": 0.05, "max_len": 128},
        {"exp_id": "Exp2b_Rank_32", "factor": "LoRA Rank (r)", "label": "r=32, alpha=64", "lr": 2e-4, "r": 32, "alpha": 64, "dropout": 0.05, "max_len": 128},
        {"exp_id": "Exp3a_Drop_0.0", "factor": "LoRA Dropout", "label": "dropout=0.0", "lr": 2e-4, "r": 16, "alpha": 32, "dropout": 0.0, "max_len": 128},
        {"exp_id": "Exp3b_Drop_0.3", "factor": "LoRA Dropout", "label": "dropout=0.3", "lr": 2e-4, "r": 16, "alpha": 32, "dropout": 0.3, "max_len": 128},
        {"exp_id": "Exp4a_Len_64", "factor": "Sequence Length", "label": "max_len=64", "lr": 2e-4, "r": 16, "alpha": 32, "dropout": 0.05, "max_len": 64},
        {"exp_id": "Exp4b_Len_160", "factor": "Sequence Length", "label": "max_len=160", "lr": 2e-4, "r": 16, "alpha": 32, "dropout": 0.05, "max_len": 160},
    ]

    out_path = "results/controlled_experiments.json"
    os.makedirs("results", exist_ok=True)
    runs = []
    done_ids = set()
    if (not force) and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if (
            prev.get("train_subset_size") == train_subset_size
            and prev.get("epochs_per_run") == epochs
            and prev.get("hardware", {}).get("gpu_name") == hw["gpu_name"]
        ):
            runs = prev.get("runs", [])
            done_ids = {r["exp_id"] for r in runs}

    def _build_payload() -> dict:
        best = min(runs, key=lambda r: (r["best_val_loss"], -r.get("val_gen_rougeL", 0.0))) if runs else None
        return {
            "study_design": "One-Factor-At-A-Time (OFAT) Controlled Study on LoRA Turkish-GPT-2 (Trainable EOS)",
            "hardware": hw,
            "train_subset_size": train_subset_size,
            "eval_split": f"data/val.csv (5,000 NLL + {val_gen_samples} stratified generation)",
            "epochs_per_run": epochs,
            "seed": seed,
            "best_exp_id": best["exp_id"] if best else None,
            "best_hyperparams": best["hyperparams"] if best else None,
            "runs": runs,
        }

    out = _build_payload()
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
            train_new_tokens=True,
            train_subset_size=train_subset_size,
            seed=seed,
            save_dir=None,
            out_json=None,
        )

        merged = model.merge_and_unload().to(device)
        if device.type == "cuda":
            merged = merged.to(dtype=torch.float16)
        merged.eval()

        hyps = []
        for q in val_queries:
            rep, _ = generate_gpt2_reply(merged, tok, q, device, max_new_tokens=48, min_new_tokens=5, num_beams=2)
            hyps.append(rep)
        gen_metrics = compute_generation_metrics(val_refs, hyps)

        runs.append({
            "exp_id": sp["exp_id"],
            "factor": sp["factor"],
            "label": sp["label"],
            "hardware": hw,
            "hyperparams": {
                "lr": sp["lr"],
                "lora_r": sp["r"],
                "lora_alpha": sp["alpha"],
                "lora_dropout": sp["dropout"],
                "max_len": sp["max_len"],
                "train_new_tokens": True,
                "epochs": epochs,
                "batch_size": batch_size,
                "grad_accum_steps": grad_accum_steps,
                "effective_batch_size": batch_size * grad_accum_steps,
                "train_subset_size": train_subset_size,
            },
            "trainable_parameters": res["trainable_parameters"],
            "trainable_percentage": res["trainable_percentage"],
            "final_train_loss": res["training_history"]["train_loss"][-1],
            "train_eval_loss": res["train_eval_loss"],
            "best_val_loss": res["best_val_loss"],
            "best_val_ppl": res["best_val_ppl"],
            "best_val_word_ppl": res["best_val_word_ppl"],
            "best_val_bpc": res["best_val_bpc"],
            "gen_gap": res["generalization_gap"],
            "train_time_sec": res["total_train_time_sec"],
            "peak_vram_mb": res["peak_vram_mb"],
            "val_gen_bleu1": gen_metrics["bleu1"],
            "val_gen_rougeL": gen_metrics["rougeL"],
            "val_gen_distinct2": gen_metrics["distinct2"],
            "val_gen_ends_with_punct_pct": gen_metrics["ends_with_punct_pct"],
            "val_gen_bigram_repeat_pct": gen_metrics["bigram_repeat_rate_pct"],
            "history": res["training_history"],
        })
        out = _build_payload()
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        del merged, model
        torch.cuda.empty_cache()

    print(f"\n✔ Kontrollü deneyler kaydedildi: {out_path} (En iyi: {out['best_exp_id']})")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="OFAT kontrollü hiperparametre deneylerini çalıştırır.")
    parser.add_argument("--force", action="store_true", help="Önbelleği yoksay ve sıfırdan çalıştır.")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    run_controlled_experiments(epochs=args.epochs, force=args.force)


if __name__ == "__main__":
    main()
