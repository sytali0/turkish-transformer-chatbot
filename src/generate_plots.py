"""
Tüm Yayın Kalitesindeki (300 DPI) Grafikleri Dinamik Olarak Üreten Görselleştirme Modülü.
Hiçbir sabit sayı içermez; tüm değerleri `data/preprocessing_summary.json` ve `results/*.json`
dosyalarından okuyarak `figures/01..13_*.png` dosyalarını oluşturur.
"""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import configure_utf8_stdio

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Liberation Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "tfidf": "#64748B",
    "bilstm": "#D97706",
    "gpt2_zeroshot": "#DC2626",
    "gpt2_full": "#1D4ED8",
    "gpt2_lora": "#059669",
}


def _load_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_eda(figures_dir: str = "figures") -> None:
    summary = _load_json("data/preprocessing_summary.json")
    if not summary:
        return

    splits = summary["splits"]
    ratios = summary.get("split_ratios", {"train": 0.8, "validation": 0.1, "test": 0.1})
    labels = [
        f"Eğitim (Train)\n%{ratios['train']*100:.1f}",
        f"Doğrulama (Val)\n%{ratios['validation']*100:.1f}",
        f"Test\n%{ratios['test']*100:.1f}",
    ]
    sizes = [splits["train"], splits["validation"], splits["test"]]
    cols = ["#1D4ED8", "#059669", "#D97706"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    bars = ax1.bar(labels, sizes, color=cols, width=0.52, edgecolor="black", alpha=0.9)
    ax1.set_title(
        f"Sızıntısız Veri Bölümleme (Toplam: {summary['total_clean_pairs']:,} Çift)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.set_ylabel("Diyalog Çifti Sayısı", fontsize=10.5)
    ax1.set_ylim(0, max(sizes) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars:
        yv = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, yv + max(sizes) * 0.02, f"{yv:,}", ha="center", fontweight="bold", fontsize=10.5)

    ax2.pie(
        sizes,
        labels=[f"Train ({sizes[0]:,})", f"Val ({sizes[1]:,})", f"Test ({sizes[2]:,})"],
        autopct="%1.1f%%",
        startangle=140,
        colors=cols,
        wedgeprops={"width": 0.55, "edgecolor": "white"},
        textprops={"fontsize": 10, "fontweight": "bold"},
    )
    ax2.set_title("Grup-Stratifiye Bölümleme Oranları (0 Çapraz Sızıntı)", fontsize=11.2, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "01_veri_bolumleme_split.png"), dpi=300)
    plt.close()

    all_df = pd.concat(
        [pd.read_csv(f"data/{s}.csv", usecols=["girdi", "yanit"]) for s in ("train", "val", "test")],
        ignore_index=True,
    )
    inp_lens = all_df["girdi"].astype(str).apply(lambda x: len(x.split()))
    tgt_lens = all_df["yanit"].astype(str).apply(lambda x: len(x.split()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    ax1.hist(inp_lens, bins=30, color="#2563EB", edgecolor="black", alpha=0.82)
    ax1.axvline(
        inp_lens.mean(),
        color="#DC2626",
        linestyle="--",
        linewidth=2,
        label=f"Ortalama: {summary['avg_input_words']} (Medyan: {summary['median_input_words']})",
    )
    ax1.set_title("Kullanıcı Girdisi Kelime Uzunluğu Dağılımı", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Kelime Sayısı", fontsize=10.5)
    ax1.set_ylabel("Frekans", fontsize=10.5)
    ax1.legend(fontsize=9.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.hist(tgt_lens, bins=35, color="#059669", edgecolor="black", alpha=0.82)
    ax2.axvline(
        tgt_lens.mean(),
        color="#DC2626",
        linestyle="--",
        linewidth=2,
        label=f"Ortalama: {summary['avg_target_words']} (Medyan: {summary['median_target_words']})",
    )
    ax2.set_title(
        f"Asistan Yanıtı Kelime Uzunluğu (Kelime OOV Test: %{summary['word_level_test_oov_rate_pct']} → BPE: %0)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("Kelime Sayısı", fontsize=10.5)
    ax2.set_ylabel("Frekans", fontsize=10.5)
    ax2.legend(fontsize=9.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "02_kelime_uzunlugu_dagilimi.png"), dpi=300)
    plt.close()

    details = sorted(summary["source_details"], key=lambda x: x["count"])
    lbls = [f"{d['label']}\n({d['domain']})" for d in details]
    vals = [d["count"] for d in details]
    pcts = [d["percentage"] for d in details]

    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=300)
    bars = ax.barh(lbls, vals, color="#4F46E5", edgecolor="black", alpha=0.88)
    ax.set_title(
        f"{summary['total_clean_pairs']:,} Türkçe Diyalog Çiftinin {len(details)} Hugging Face Kaynağına Dağılımı",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Diyalog Çifti Sayısı", fontsize=10.5)
    ax.set_xlim(0, max(vals) * 1.24)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for b, p in zip(bars, pcts):
        w = b.get_width()
        ax.text(w + max(vals) * 0.015, b.get_y() + b.get_height() / 2, f"{int(w):,} (%{p})", va="center", fontweight="bold", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "03_veri_kaynaklari_dagilimi.png"), dpi=300)
    plt.close()


def plot_training_curves(figures_dir: str = "figures") -> None:
    bilstm = _load_json("results/bilstm_train_history.json")
    full = _load_json("results/gpt2_full_train_history.json")
    lora = _load_json("results/gpt2_lora_train_history.json")
    if not (bilstm and full and lora):
        return

    lora_r = lora.get("config", {}).get("lora_r", 16)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)
    panels = [
        (axes[0], bilstm, "Seq2Seq Bi-LSTM + Attention", COLORS["bilstm"]),
        (axes[1], full, "Model 1: Full FT GPT-2", COLORS["gpt2_full"]),
        (axes[2], lora, f"Model 2: LoRA GPT-2 (r={lora_r})", COLORS["gpt2_lora"]),
    ]
    for ax, data, title, col in panels:
        h = data["training_history"]
        ep = h["epoch"]
        ax.plot(ep, h["train_loss"], marker="o", linewidth=2.2, linestyle="--", color="#334155", label="Train Loss (eğitim)")
        ax.plot(ep, h["val_loss"], marker="s", linewidth=2.4, color=col, label="Val Loss")
        best_ep = data["best_epoch"]
        ax.axvline(best_ep, color="#DC2626", linestyle=":", linewidth=1.8, label=f"En İyi / Durdurma (Ep {best_ep})")
        ax.set_title(
            f"{title}\n(Best Val={data['best_val_loss']}, Eval-Gap={data['generalization_gap']:+.3f})",
            fontsize=10.3,
            fontweight="bold",
        )
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel("Cross-Entropy Loss", fontsize=10)
        ax.set_xticks(ep)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.3, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "04_training_curves_all_models.png"), dpi=300)
    plt.close()


def plot_test_evaluation(figures_dir: str = "figures") -> None:
    test_res = _load_json("results/test_evaluation_summary.json")
    if not test_res:
        return
    mods = test_res["models"]
    n_gen = test_res.get("generation_eval_samples", 500)

    nll_keys = ["bilstm", "gpt2_zeroshot", "gpt2_full", "gpt2_lora"]
    nll_labels = ["Bi-LSTM\n(Sıfırdan)", "Zero-Shot\nGPT-2", "Full FT\nGPT-2", "LoRA\nGPT-2"]
    wppls = [mods[k]["nll_metrics"]["word_ppl"] for k in nll_keys]
    bpcs = [mods[k]["nll_metrics"]["bpc"] for k in nll_keys]
    cols = [COLORS[k] for k in nll_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    b1 = ax1.bar(nll_labels, wppls, color=cols, width=0.52, edgecolor="black")
    ax1.set_title("Held-Out Test: Tokenizer-Bağımsız Word-PPL (Düşük = İyi)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Kelime Başına Perplexity (Word-PPL)", fontsize=10)
    ax1.set_ylim(0, max(wppls) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b1:
        yv = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, yv + max(wppls) * 0.02, f"{yv:.1f}", ha="center", fontweight="bold", fontsize=9.5)

    b2 = ax2.bar(nll_labels, bpcs, color=cols, width=0.52, edgecolor="black")
    ax2.set_title("Held-Out Test: Bits-Per-Character / BPC (Düşük = İyi)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Karakter Başına Bit (BPC)", fontsize=10)
    ax2.set_ylim(0, max(bpcs) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b2:
        yv = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, yv + max(bpcs) * 0.02, f"{yv:.3f}", ha="center", fontweight="bold", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "05_test_perplexity_and_bpc.png"), dpi=300)
    plt.close()

    all_keys = ["tfidf", "bilstm", "gpt2_zeroshot", "gpt2_full", "gpt2_lora"]
    short_names = {"tfidf": "TF-IDF", "bilstm": "Bi-LSTM", "gpt2_zeroshot": "Zero-Shot", "gpt2_full": "Full FT", "gpt2_lora": "LoRA"}
    has_bs = all("bertscore_f1" in mods[k]["generation_metrics"] for k in all_keys)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=300)
    m_left = ["bleu1", "bleu2", "rouge1", "rougeL"]
    l_labels = ["BLEU-1", "BLEU-2", "ROUGE-1", "ROUGE-L"]
    if has_bs:
        m_left.append("bertscore_f1")
        l_labels.append("BERTScore-F1")
    x = np.arange(len(m_left))
    w = 0.155
    for i, k in enumerate(all_keys):
        vals = [mods[k]["generation_metrics"][m] for m in m_left]
        ax1.bar(x + (i - 2) * w, vals, width=w, label=short_names[k], color=COLORS[k], edgecolor="black", linewidth=0.7)
    ax1.set_title(f"Test Kümesi (N={n_gen}): BLEU, Türkçe ROUGE" + (" ve BERTScore (%)" if has_bs else " (%)"), fontsize=10.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(l_labels, fontweight="bold", fontsize=9)
    ax1.set_ylabel("Skor (%)", fontsize=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.3, ncol=2)

    m_right = ["token_f1", "distinct1", "distinct2"]
    r_labels = ["Token F1", "Distinct-1", "Distinct-2"]
    if "ends_with_punct_pct" in mods["gpt2_full"]["generation_metrics"]:
        m_right.append("ends_with_punct_pct")
        r_labels.append("Bitiş Nokt.(%)")
    x2 = np.arange(len(m_right))
    for i, k in enumerate(all_keys):
        vals = [mods[k]["generation_metrics"].get(m, 0.0) for m in m_right]
        ax2.bar(x2 + (i - 2) * w, vals, width=w, label=short_names[k], color=COLORS[k], edgecolor="black", linewidth=0.7)
    ax2.set_title(f"Test Kümesi (N={n_gen}): Token F1, Çeşitlilik ve Düzgün Bitiş (%)", fontsize=10.8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(r_labels, fontweight="bold", fontsize=9)
    ax2.set_ylabel("Skor (%)", fontsize=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.3, ncol=2)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "06_test_bleu_rouge_distinct.png"), dpi=300)
    plt.close()

    neural_keys = ["bilstm", "gpt2_full", "gpt2_lora"]
    n_lbls = ["Bi-LSTM\n(Sıfırdan)", "Full FT\nGPT-2", "LoRA\nGPT-2"]
    tr_params = [mods[k]["trainable_parameters"] / 1e6 for k in neural_keys]
    tr_mins = [(mods[k]["total_train_time_sec"] or 0.0) / 60.0 for k in neural_keys]
    lat_keys = ["tfidf", "bilstm", "gpt2_full", "gpt2_lora"]
    lat_lbls = ["TF-IDF", "Bi-LSTM", "Full FT", "LoRA"]
    lat_mean = [mods[k]["latency"]["mean_ms"] for k in lat_keys]
    lat_p95 = [mods[k]["latency"]["p95_ms"] for k in lat_keys]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.7), dpi=300)
    b_p = ax1.bar(n_lbls, tr_params, color=[COLORS[k] for k in neural_keys], width=0.5, edgecolor="black")
    ax1.set_title("Eğitilebilir Parametre Sayısı (Milyon)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Milyon Parametre", fontsize=10)
    ax1.set_ylim(0, max(tr_params) * 1.24)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, k in zip(b_p, neural_keys):
        yv = b.get_height()
        pct = mods[k]["trainable_percentage"]
        ax1.text(b.get_x() + b.get_width() / 2, yv + max(tr_params) * 0.025, f"{yv:.2f}M\n(%{pct})", ha="center", fontweight="bold", fontsize=9)

    b_t = ax2.bar(n_lbls, tr_mins, color=[COLORS[k] for k in neural_keys], width=0.5, edgecolor="black")
    ax2.set_title("Toplam Eğitim Süresi (Dakika)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Süre (dk)", fontsize=10)
    ax2.set_ylim(0, max(tr_mins) * 1.24)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b, k in zip(b_t, neural_keys):
        yv = b.get_height()
        vram = mods[k].get("peak_vram_mb", 0.0)
        ax2.text(b.get_x() + b.get_width() / 2, yv + max(tr_mins) * 0.03, f"{yv:.1f} dk\n({vram:.0f} MB)", ha="center", fontweight="bold", fontsize=8.5)

    xl = np.arange(len(lat_keys))
    ax3.bar(xl - 0.18, lat_mean, width=0.35, color="#2563EB", edgecolor="black", label="Ortalama (ms)")
    ax3.bar(xl + 0.18, lat_p95, width=0.35, color="#F59E0B", edgecolor="black", label="P95 (ms)")
    ax3.set_title("Test Çıkarım Gecikmesi (Latency)", fontsize=10.5, fontweight="bold")
    ax3.set_xticks(xl)
    ax3.set_xticklabels(lat_lbls, fontweight="bold")
    ax3.set_ylabel("Milisaniye (ms)", fontsize=10)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "07_efficiency_params_vram_latency.png"), dpi=300)
    plt.close()


def plot_controlled_experiments(figures_dir: str = "figures") -> None:
    ce = _load_json("results/controlled_experiments.json")
    if not ce:
        return
    runs = {r["exp_id"]: r for r in ce["runs"]}
    base_len = runs.get("Exp0_Base", {}).get("hyperparams", {}).get("max_len", 128)
    panels = [
        ("1. Öğrenme Oranı (Learning Rate)", ["Exp1a_LR_5e-5", "Exp0_Base", "Exp1b_LR_1e-3"], ["5e-5", "2e-4 (Base)", "1e-3"]),
        ("2. LoRA Derecesi (Rank r)", ["Exp2a_Rank_4", "Exp0_Base", "Exp2b_Rank_32"], ["r=4", "r=16 (Base)", "r=32"]),
        ("3. LoRA Dropout Oranı", ["Exp3a_Drop_0.0", "Exp0_Base", "Exp3b_Drop_0.3"], ["0.0", "0.05 (Base)", "0.3"]),
        ("4. Dizi Uzunluğu (max_len)", ["Exp4a_Len_64", "Exp0_Base", "Exp4b_Len_160"], ["64", f"{base_len} (Base)", "160"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=300)
    for ax, (title, ids, xlbls) in zip(axes.ravel(), panels):
        wppls = [runs[i]["best_val_word_ppl"] for i in ids]
        rls = [runs[i]["val_gen_rougeL"] for i in ids]
        x = np.arange(len(ids))
        ax_t = ax.twinx()

        b1 = ax.bar(x - 0.17, wppls, width=0.33, color="#1D4ED8", edgecolor="black", label="Val Word-PPL (↓)")
        b2 = ax_t.bar(x + 0.17, rls, width=0.33, color="#059669", edgecolor="black", label="Val ROUGE-L % (↑)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(xlbls, fontweight="bold")
        ax.set_ylabel("Word-PPL (Düşük=İyi)", color="#1D4ED8", fontsize=9.5, fontweight="bold")
        ax_t.set_ylabel("ROUGE-L % (Yüksek=İyi)", color="#059669", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, max(wppls) * 1.25)
        ax_t.set_ylim(0, max(rls) * 1.32 + 1)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        for b in b1:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(wppls) * 0.02, f"{b.get_height():.1f}", ha="center", fontsize=8.5, fontweight="bold")
        for b in b2:
            ax_t.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}", ha="center", fontsize=8.5, fontweight="bold")

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_t.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "08_controlled_experiments.png"), dpi=300)
    plt.close()


def plot_ablation(figures_dir: str = "figures") -> None:
    ab = _load_json("results/ablation_results.json")
    if not ab:
        return

    short_map_a = {
        "BiLSTM_Full": "Full\nBi-LSTM",
        "BiLSTM_NoAttn": "Without\nAttention",
        "BiLSTM_NoDrop": "Without\nDropout",
        "LSTM_Uni_NoAttn": "Uni-LSTM\nNo Attn",
    }
    short_map_b = {
        "GPT2_ZeroShot": "Zero-Shot\nGPT-2",
        "GPT2_LoRA_Full": "LoRA Full\n(EOS ✓)",
        "GPT2_LoRA_FrozenEOS": "Frozen\nEOS ✗",
        "GPT2_LoRA_NoPromptMask": "No Prompt\nMasking",
        "GPT2_LoRA_AttnOnly": "LoRA\nc_attn Only",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=300)
    ga = ab["group_a_bilstm"]
    la = [short_map_a.get(x["ablation_id"], x["ablation_id"]) for x in ga]
    va = [x["best_val_word_ppl"] for x in ga]
    ra = [x["val_gen_rougeL"] for x in ga]
    xa = np.arange(len(ga))
    ax1_t = ax1.twinx()
    b1 = ax1.bar(xa - 0.17, va, width=0.33, color="#D97706", edgecolor="black", label="Val Word-PPL (↓)")
    b2 = ax1_t.bar(xa + 0.17, ra, width=0.33, color="#475569", edgecolor="black", label="Val ROUGE-L % (↑)")
    ax1.set_title("Grup A: Seq2Seq Bi-LSTM Mimari Ablasyonu", fontsize=11, fontweight="bold")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(la, fontweight="bold", fontsize=8.8)
    ax1.set_ylabel("Word-PPL", color="#B45309", fontweight="bold")
    ax1_t.set_ylabel("ROUGE-L (%)", color="#334155", fontweight="bold")
    ax1.set_ylim(0, max(va) * 1.25)
    ax1_t.set_ylim(0, max(ra) * 1.35 + 1)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + max(va) * 0.02, f"{b.get_height():.1f}", ha="center", fontsize=8.2, fontweight="bold")
    for b in b2:
        ax1_t.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}", ha="center", fontsize=8.2, fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_t.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.3)

    gb = ab["group_b_gpt2_lora"]
    lb = [short_map_b.get(x["ablation_id"], x["ablation_id"]) for x in gb]
    vb = [x["best_val_word_ppl"] for x in gb]
    rb = [x["val_gen_rougeL"] for x in gb]
    xb = np.arange(len(gb))
    ax2_t = ax2.twinx()
    b3 = ax2.bar(xb - 0.17, vb, width=0.33, color="#059669", edgecolor="black", label="Val Word-PPL (↓)")
    b4 = ax2_t.bar(xb + 0.17, rb, width=0.33, color="#1D4ED8", edgecolor="black", label="Val ROUGE-L % (↑)")
    ax2.set_title("Grup B: Turkish-GPT-2 / LoRA Tasarım Ablasyonu", fontsize=11, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(lb, fontweight="bold", fontsize=8.4)
    ax2.set_ylabel("Word-PPL", color="#047857", fontweight="bold")
    ax2_t.set_ylabel("ROUGE-L (%)", color="#1E40AF", fontweight="bold")
    ax2.set_ylim(0, max(vb) * 1.25)
    ax2_t.set_ylim(0, max(rb) * 1.35 + 1)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b3:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vb) * 0.02, f"{b.get_height():.1f}", ha="center", fontsize=8.0, fontweight="bold")
    for b in b4:
        ax2_t.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}", ha="center", fontsize=8.0, fontweight="bold")
    h3, l3 = ax2.get_legend_handles_labels()
    h4, l4 = ax2_t.get_legend_handles_labels()
    ax2.legend(h3 + h4, l3 + l4, loc="upper right", fontsize=8.3)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "09_ablation_study.png"), dpi=300)
    plt.close()


def plot_xai(figures_dir: str = "figures") -> None:
    xai = _load_json("results/xai_summary.json")
    if not xai:
        return

    n_show = min(2, len(xai["bilstm_attention"]))
    fig, axes = plt.subplots(1, n_show, figsize=(14, 5.4), dpi=300)
    if n_show == 1:
        axes = [axes]
    for ax, item, idx in zip(axes, xai["bilstm_attention"][:n_show], range(1, n_show + 1)):
        mat = np.array(item["bahdanau_attention_matrix"])
        src = item["source_tokens"][: mat.shape[1]]
        gen = item["generated_tokens"][: mat.shape[0]]
        if mat.shape[0] > 14:
            mat = mat[:14, :]
            gen = gen[:14]
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(np.arange(len(src)))
        ax.set_xticklabels(src, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(len(gen)))
        ax.set_yticklabels(gen, fontsize=8.5)
        ax.set_title(f"Bi-LSTM Bahdanau Dikkat Matrisi (Test Örneği {idx})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Girdi Alt-Kelimeleri (Encoder)", fontsize=9.5)
        ax.set_ylabel("Üretilen Alt-Kelimeler (Decoder)", fontsize=9.5)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "10_xai_bilstm_attention.png"), dpi=300)
    plt.close()

    fig, axes = plt.subplots(2, n_show, figsize=(14.5, 9.2), dpi=300)
    if n_show == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    for col_idx in range(n_show):
        f_item = xai["gpt2_full_xai"][col_idx]
        l_item = xai["gpt2_lora_xai"][col_idx]

        mat = np.array(f_item["cross_attention_matrix"])[:12, :]
        q_toks = f_item["question_tokens"]
        r_toks = f_item["reply_tokens"][: mat.shape[0]]
        ax_top = axes[0, col_idx]
        im = ax_top.imshow(mat, aspect="auto", cmap="Blues")
        ax_top.set_xticks(np.arange(len(q_toks)))
        ax_top.set_xticklabels(q_toks, rotation=45, ha="right", fontsize=8)
        ax_top.set_yticks(np.arange(len(r_toks)))
        ax_top.set_yticklabels(r_toks, fontsize=8)
        ax_top.set_title(f"Full FT GPT-2 Öz-Dikkat Haritası (Test Örneği {col_idx + 1})", fontsize=10.5, fontweight="bold")
        fig.colorbar(im, ax=ax_top, fraction=0.04, pad=0.03)

        ax_bot = axes[1, col_idx]
        sal_f = f_item["gradient_saliency"]
        sal_l = l_item["gradient_saliency"]
        x = np.arange(len(q_toks))
        ax_bot.bar(x - 0.18, sal_f, width=0.35, color=COLORS["gpt2_full"], edgecolor="black", label="Full FT GPT-2")
        ax_bot.bar(x + 0.18, sal_l, width=0.35, color=COLORS["gpt2_lora"], edgecolor="black", label="LoRA GPT-2")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(q_toks, rotation=45, ha="right", fontsize=8.5)
        ax_bot.set_ylabel("Normalize Girdi Önemi (Grad×Input)", fontsize=9.5)
        ax_bot.set_title(f"Girdi Kanıtı Duyarlılığı (Test Örneği {col_idx + 1})", fontsize=10.5, fontweight="bold")
        ax_bot.grid(axis="y", linestyle="--", alpha=0.35)
        ax_bot.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "11_xai_gpt2_attention_saliency.png"), dpi=300)
    plt.close()


def plot_error_and_qualitative(figures_dir: str = "figures") -> None:
    err = _load_json("results/error_analysis_summary.json")
    if not err:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)
    buckets = list(err["by_input_length"].keys())
    mkeys = ["tfidf", "bilstm", "gpt2_full", "gpt2_lora"]
    mnames = {"tfidf": "TF-IDF", "bilstm": "Bi-LSTM", "gpt2_full": "Full FT GPT-2", "gpt2_lora": "LoRA GPT-2"}
    xb = np.arange(len(buckets))
    w = 0.19
    for i, mk in enumerate(mkeys):
        vals = [err["by_input_length"][b]["models"][mk]["rougeL"] for b in buckets]
        ax1.bar(xb + (i - 1.5) * w, vals, width=w, label=mnames[mk], color=COLORS[mk], edgecolor="black", linewidth=0.7)
    ax1.set_title("Girdi Uzunluğuna Göre ROUGE-L Başarımı", fontsize=11, fontweight="bold")
    ax1.set_xticks(xb)
    ax1.set_xticklabels(buckets, fontweight="bold", fontsize=9)
    ax1.set_ylabel("ROUGE-L (%)", fontsize=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    sources_sorted = sorted(err["by_source"].items(), key=lambda kv: kv[1]["count"], reverse=True)[:5]
    domain_wrap = {
        "Genel Bilgi / Karma SFT": "Genel Bilgi /\nKarma SFT",
        "Genel Sohbet": "Genel\nSohbet",
        "Müşteri Hizmetleri": "Müşteri\nHizmetleri",
        "Günlük Yaşam Diyaloğu": "Günlük Yaşam\nDiyaloğu",
        "Çok Turlu Soru-Cevap": "Çok Turlu\nSoru-Cevap",
        "Günlük Konuşma": "Günlük\nKonuşma",
    }
    s_lbls = [f"{domain_wrap.get(kv[1]['domain'], kv[1]['domain'])}\n(n={kv[1]['count']})" for kv in sources_sorted]
    xs = np.arange(len(sources_sorted))
    for i, mk in enumerate(mkeys):
        vals = [kv[1]["models"][mk]["rougeL"] for kv in sources_sorted]
        ax2.bar(xs + (i - 1.5) * w, vals, width=w, label=mnames[mk], color=COLORS[mk], edgecolor="black", linewidth=0.7)
    ax2.set_title("Veri Alanına (Domain) Göre ROUGE-L Başarımı", fontsize=11, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(s_lbls, fontweight="bold", fontsize=8.5)
    ax2.set_ylabel("ROUGE-L (%)", fontsize=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "12_error_analysis_breakdown.png"), dpi=300)
    plt.close()

    q_scores = err["qualitative_evaluation"]["scores"]
    n_qual = err["qualitative_evaluation"].get("num_evaluated_dialogues", 30)
    crit = ["Akıcılık\n(Fluency)", "Tutarlılık\n(Coherence)", "Alaka\n(Relevance)", "Genel\nOrtalama"]
    keys = ["fluency", "coherence", "relevance", "overall"]
    mod_list = [
        ("DL Baseline: Seq2Seq Bi-LSTM", COLORS["bilstm"]),
        ("Model 1: Full FT GPT-2", COLORS["gpt2_full"]),
        ("Model 2: LoRA GPT-2", COLORS["gpt2_lora"]),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=300)
    xq = np.arange(len(crit))
    wq = 0.25
    for i, (mname, col) in enumerate(mod_list):
        vals = [q_scores[mname][k] for k in keys]
        bars = ax.bar(xq + (i - 1) * wq, vals, width=wq, label=mname, color=col, edgecolor="black")
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", fontsize=8.8, fontweight="bold")
    ax.set_title(f"Denetlenmiş Niteliksel Değerlendirme ({n_qual} Test Diyaloğu, 1–5 Likert)", fontsize=11.5, fontweight="bold")
    ax.set_xticks(xq)
    ax.set_xticklabels(crit, fontweight="bold")
    ax.set_ylabel("Ortalama Puan (1–5)", fontsize=10.5)
    ax.set_ylim(0, 5.8)
    ax.axhline(5.0, color="#94A3B8", linestyle=":", linewidth=1)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=3, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "13_qualitative_evaluation.png"), dpi=300)
    plt.close()


def generate_all_plots(figures_dir: str = "figures") -> None:
    configure_utf8_stdio()
    os.makedirs(figures_dir, exist_ok=True)
    plot_eda(figures_dir)
    plot_training_curves(figures_dir)
    plot_test_evaluation(figures_dir)
    plot_controlled_experiments(figures_dir)
    plot_ablation(figures_dir)
    plot_xai(figures_dir)
    plot_error_and_qualitative(figures_dir)
    generated = sorted(os.listdir(figures_dir))
    print(f"Üretilen grafik sayısı ({figures_dir}/): {len(generated)} -> {generated}")


if __name__ == "__main__":
    generate_all_plots()
