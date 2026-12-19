<a id="top"></a>

# Turkish Transformer Chatbot — Fine-Tuning & Seq2Seq Comparative Benchmark

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.6-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-6F42C1)
![License](https://img.shields.io/badge/License-MIT-green)

> 🇬🇧 **English** | [🇹🇷 Türkçe](#-türkçe)

**Author:** Seyit Ali Arslan (`240711024`)  
**Department:** Artificial Intelligence and Data Engineering, Atatürk University  
**Course:** Deep Learning

This repository presents a rigorous, leak-free comparative study of Turkish single-turn dialogue generation across three modeling paradigms:
1. **Classical Retrieval:** TF-IDF Retrieval (`50k` terms)
2. **From-Scratch Deep Learning Baseline:** 2-Layer Seq2Seq Bi-LSTM + Bahdanau Attention (`12k` Byte-Level BPE trained strictly on `train.csv`)
3. **Pretrained Transformer:** `redrussianarmy/gpt2-turkish-cased` evaluated under **Zero-Shot**, **Full Fine-Tuning**, and **LoRA / PEFT**

All models share an identical stratified, deduplicated dataset split and are evaluated using fair, tokenizer-independent metrics (Word-Level Perplexity, Bits Per Character, BLEU, ROUGE-L, Distinct-2), controlled One-Factor-at-a-Time (OFAT) experiments, ablation studies, explainability (XAI), and qualitative/error analysis.

---

## Deliverables & Reports

| Deliverable | Description | Location |
| :--- | :--- | :--- |
| **Final Report (PDF / TeX)** | IEEE/academic-style 10–15 page research report | [`report/final_report.pdf`](./report/final_report.pdf) · [`report/final_report.tex`](./report/final_report.tex) |
| **Final Presentation (PDF / TeX)** | 16-slide defense presentation with charts and live demo screenshots | [`report/final_presentation.pdf`](./report/final_presentation.pdf) · [`report/final_presentation.tex`](./report/final_presentation.tex) |
| **EDA & Results Walkthrough** | Executed Jupyter notebook with embedded outputs and visualizations | [`notebooks/01_eda_and_results_walkthrough.ipynb`](./notebooks/01_eda_and_results_walkthrough.ipynb) |
| **Google Colab Experiments** | T4/L4 GPU notebook for controlled experiments & ablations | [`notebooks/colab_run_experiments_and_ablation.ipynb`](./notebooks/colab_run_experiments_and_ablation.ipynb) |
| **Full Reproducible Colab Pipeline** | End-to-end one-click cloud GPU pipeline | [`notebooks/colab_full_reproducible_pipeline.ipynb`](./notebooks/colab_full_reproducible_pipeline.ipynb) |
| **Project Proposal** | Original course proposal (beginning of semester) | [`proposal.pdf`](./proposal.pdf) · [`proposal.tex`](./proposal.tex) |

---

## Dataset & Leak-Free Preprocessing

`100,000` raw dialogue pairs collected from 7 open Turkish Hugging Face SFT/dialogue datasets underwent cleaning, Unicode NFC normalization, length filtering (`input: 2–35`, `target: 2–45` words), and exact/cross-split deduplication down to `78,268` unique candidates. A stratified split (`stratify=source`, `seed=42`) produced **`50,000` dialogue pairs**:

- **Train (`data/train.csv`):** `40,000` pairs (`80.0%`) — mean input `12.62` words (median `11`), target `22.66` words (median `23`)
- **Validation (`data/val.csv`):** `5,000` pairs (`10.0%`) — used exclusively for early stopping, hyperparameter tuning, and ablations
- **Test (`data/test.csv`):** `5,000` pairs (`10.0%`) — strictly held out from training, tokenizer fitting, and model selection

| # | Dataset Source (Hugging Face ID) | Domain | Samples | Share (%) |
| :-: | :--- | :--- | :---: | :---: |
| 1 | [`Ba2han/Turkish_Chat-1402`](https://huggingface.co/datasets/Ba2han/Turkish_Chat-1402) | General Knowledge / Mixed SFT | `27,816` | `55.63%` |
| 2 | [`cisimcik/turkish-chat-max-25k`](https://huggingface.co/datasets/cisimcik/turkish-chat-max-25k) | General Chat | `6,373` | `12.75%` |
| 3 | [`emreseyhan/Turkish-customer-service-conversations`](https://huggingface.co/datasets/emreseyhan/Turkish-customer-service-conversations) | Customer Service | `5,756` | `11.51%` |
| 4 | [`3nesdeniz/turkish-daily-dialogues-5k`](https://huggingface.co/datasets/3nesdeniz/turkish-daily-dialogues-5k) | Daily Life Dialogue | `4,521` | `9.04%` |
| 5 | [`odmow/turkish-dialogues`](https://huggingface.co/datasets/odmow/turkish-dialogues) | Casual Conversation | `2,727` | `5.45%` |
| 6 | [`kilicai/turkish-sft-multi-turn-dialogue-10k`](https://huggingface.co/datasets/kilicai/turkish-sft-multi-turn-dialogue-10k) | Multi-Turn Q&A | `2,680` | `5.36%` |
| 7 | [`sixfingerdev/chatbot-turkish-dataset-sixfinger-2b`](https://huggingface.co/datasets/sixfingerdev/chatbot-turkish-dataset-sixfinger-2b) | General Chatbot SFT | `127` | `0.25%` |

- **Tokenizer Leakage Prevention:** The custom `12,000`-token Byte-Level BPE (`tokenizer/turkish_bpe_12k.json`) for Bi-LSTM was trained **exclusively on `train.csv`** (`0.0%` OOV vs. `4.23%` word-level test OOV on a `111,481`-word vocabulary).
- **GPT-2 Embedding Alignment:** The mismatch between `len(tokenizer) = 50,258` (`eos_token_id = 50,257`) and the pretrained embedding table (`50,257`) in `redrussianarmy/gpt2-turkish-cased` is resolved via `resize_token_embeddings(len(tokenizer))` across all training, evaluation, ablation, XAI, and inference modules.

---

## Main Experimental Results (Held-Out `test.csv`, N=5,000 NLL / N=500 Generation)

Experiments ran on an `NVIDIA GeForce RTX 4060 Laptop GPU` (8 GB VRAM, CUDA 12.6, PyTorch `2.14.1+cu126`, `transformers==5.27.1`, `peft==0.22.0`, `seed=42`):

| Model | Trainable Params | Best Epoch / Time | Peak VRAM | Test Loss ($\downarrow$) | Token PPL ($\downarrow$) | Word PPL ($\downarrow$) | BPC ($\downarrow$) | BLEU-1 / 2 ($\uparrow$) | ROUGE-L ($\uparrow$) | Distinct-2 ($\uparrow$) | Latency ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical: TF-IDF Retrieval** | `0` (`50k` terms) | `1.92 s` | `0 MB` | — | — | — | — | `13.89 / 8.83` | `18.68` | `89.05` | `4.56 ms` |
| **DL Baseline: Seq2Seq Bi-LSTM + Attention** | `23,110,112` (`100.0%`) | Ep `5/7` · `854.0 s` | `2,409.9 MB` | `4.9681` | `143.76` | `5,366.02` | `1.6110` | `8.61 / 4.42` | `15.61` | `56.97` | `44.33 ms` |
| **Zero-Shot Turkish-GPT-2** | `0` (`124.44M` frozen) | `0` | `0 MB` | `4.6766` | `107.40` | `1,353.99` | `1.3433` | `4.32 / 1.14` | `3.64` | `54.13` | `654.55 ms` |
| **Model 1: Full Fine-Tuned GPT-2** | `124,440,576` (`100.0%`) | Ep `3/3` · `1,926.2 s` | `4,818.2 MB` | **`3.2675`** | **`26.25`** | **`154.19`** | **`0.9386`** | `13.34 / 7.38` | `16.70` | `75.96` | `436.25 ms` |
| **Model 2: LoRA / PEFT GPT-2 (`r=16, α=32`)** | **`1,622,016` (`1.29%`)** | Ep `4/4` · `1,951.2 s` | `3,545.2 MB` | `3.8877` | `48.80` | `401.22` | `1.1167` | `10.55 / 5.02` | `9.89` | `59.82` | `656.96 ms` |

### Key Findings
- **Information-Theoretic Comparability:** Because Bi-LSTM (`12k` BPE) and GPT-2 (`50,258` BPE) use different tokenizers, **Word-PPL** and **BPC** are reported for fair comparison. Full FT GPT-2 (`Word-PPL = 154.19`, `BPC = 0.9386`) improves Word-PPL by **34.8x** over Bi-LSTM (`5,366.02`), and LoRA GPT-2 (`401.22`) achieves a **13.4x** gain while training only **1.29%** of parameters.
- **Template Effect & Long Inputs:** High template similarity in `3nesdeniz_daily_dialogues` (`n=45`) boosts TF-IDF to `95.87%` ROUGE-L on that subset; across all other domains **Full FT GPT-2** leads generative models. On **long inputs (`17+` words, `n=98`)**, Bi-LSTM drops to `9.45%` ROUGE-L while Full FT GPT-2 holds `13.98%` and LoRA GPT-2 holds `10.26%`.

---

## Controlled Experiments & Ablation Studies (`N=10,000` Subset)

### 1. OFAT Hyperparameter Experiments (LoRA GPT-2, 2 Epochs, `results/controlled_experiments.json`)

| Exp ID | Modified Factor | Val Loss ($\downarrow$) | Val Word-PPL ($\downarrow$) | Val BPC ($\downarrow$) | Val BLEU-1 ($\uparrow$) | Val ROUGE-L ($\uparrow$) | Val Distinct-2 | Trainable Params | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exp0_Base` | Base (`lr=2e-4, r=16, drop=0.05, len=112`) | `4.0887` | `567.09` | `1.1818` | `10.31` | `9.30` | `76.00` | `1,622,016` (`1.29%`) | `3,498.7 MB` |
| `Exp1a_LR_5e-5` | Learning Rate: `5e-5` | `4.1961` | `669.90` | `1.2128` | `9.35` | `8.83` | `80.44` | `1,622,016` (`1.29%`) | `3,497.8 MB` |
| `Exp1b_LR_1e-3` | Learning Rate: `1e-3` | **`3.9959`** | **`491.06`** | **`1.1550`** | `10.26` | **`9.78`** | `73.87` | `1,622,016` (`1.29%`) | `3,749.0 MB` |
| `Exp2a_Rank_4` | LoRA Rank: `r=4, alpha=8` | `4.1504` | `624.08` | `1.1996` | `9.43` | `8.75` | `77.67` | `405,504` (`0.32%`) | `3,522.8 MB` |
| `Exp2b_Rank_32` | LoRA Rank: `r=32, alpha=64` | `4.0563` | `539.30` | `1.1724` | `9.80` | `8.96` | `74.81` | `3,244,032` (`2.54%`) | `3,571.8 MB` |
| `Exp3a_Drop_0.0` | LoRA Dropout: `0.0` | `4.0877` | `566.26` | `1.1815` | `10.23` | `9.44` | `77.26` | `1,622,016` (`1.29%`) | `3,399.8 MB` |
| `Exp3b_Drop_0.3` | LoRA Dropout: `0.3` | `4.0945` | `572.27` | `1.1835` | `10.21` | `9.35` | `78.62` | `1,622,016` (`1.29%`) | `3,497.4 MB` |
| `Exp4a_Len_64` | Max Sequence Length: `64` | `4.2539` | `672.06` | `1.2193` | `9.80` | `9.03` | `77.57` | `1,622,016` (`1.29%`) | **`2,314.9 MB`** |
| `Exp4b_Len_160` | Max Sequence Length: `160` | `4.0804` | `570.62` | `1.1832` | `10.28` | `9.63` | `75.75` | `1,622,016` (`1.29%`) | `4,655.1 MB` |

### 2. Ablation Studies (`results/ablation_results.json`)

| Group | Ablation ID | Change | Val Loss ($\downarrow$) | Val Word-PPL ($\downarrow$) | Val ROUGE-L ($\uparrow$) | Observation |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Group A (Bi-LSTM, 3 Ep)** | `BiLSTM_Full` | Full (Bi-LSTM + Bahdanau + Dropout `0.2`) | `6.6590` | `104,434.15` | **`7.00`** | Highest generation ROUGE-L (`7.00`) |
| **Group A (Bi-LSTM, 3 Ep)** | `BiLSTM_NoAttn` | Bahdanau Attention removed | `6.8637` | `148,959.61` | `3.14` | Removing attention cut ROUGE-L by **55.1%** |
| **Group A (Bi-LSTM, 3 Ep)** | `BiLSTM_NoDrop` | Dropout=`0.0` (no regularization) | **`6.5779`** | **`90,710.76`** | `6.29` | Lower loss at 3 ep, lower generation (`6.29`) |
| **Group A (Bi-LSTM, 3 Ep)** | `LSTM_Uni_NoAttn` | Unidirectional LSTM, no attention | `6.8337` | `141,407.67` | `4.87` | Clear drop without bidirectionality & attention |
| **Group B (GPT-2, 2 Ep)** | `GPT2_ZeroShot` | Pretrained base (no adaptation) | `4.6721` | `1,401.50` | `4.05` | Does not follow dialogue format |
| **Group B (GPT-2, 2 Ep)** | `GPT2_LoRA_Full` | Full LoRA (`c_attn+c_proj`) + Prompt Masking | **`4.0887`** | **`567.09`** | **`9.30`** | Lowest loss and highest ROUGE-L |
| **Group B (GPT-2, 2 Ep)** | `GPT2_LoRA_NoPromptMask` | Prompt loss masking (`-100`) removed | `4.1167` | `592.30` | `8.52` | Prompt memorization lowers target accuracy |
| **Group B (GPT-2, 2 Ep)** | `GPT2_LoRA_AttnOnly` | `c_attn` target only (`589,824` params) | `4.1413` | `615.30` | `9.15` | Removing `c_proj` lowers capacity |

---

## Explainability (XAI), Qualitative & Error Analysis

- **XAI (`src/explainability.py` -> `results/xai_summary.json`):** Extracts Bi-LSTM Bahdanau attention matrices, GPT-2 last-layer mean self-attention maps, and **Gradient × Input** attribution scores on test prompts. Full FT GPT-2 focuses cleanly on semantically salient tokens (`gri`, `listeden`, `çıkarılmasını`, `adımlar`), whereas Bi-LSTM spreads weight onto fragmented subword suffixes.
- **Human Qualitative Evaluation (`results/qualitative_evaluation_30.csv`, 1–5 Likert, `N=30` dialogues):**
  - **Full FT GPT-2:** Fluency **`4.00`**, Coherence **`3.17`**, Relevance **`2.73`**, Overall **`3.30 / 5.00`**
  - **LoRA GPT-2:** Fluency `2.93`, Coherence `2.30`, Relevance `2.23`, Overall `2.49 / 5.00`
  - **Seq2Seq Bi-LSTM:** Fluency `2.07`, Coherence `1.80`, Relevance `1.80`, Overall `1.89 / 5.00`
- **Error Taxonomy (`N=500`):** LoRA GPT-2 shows high repetition (`bigram_repeat_rate_pct = 77.8%`, mean length ratio `1.42x`), while Full FT GPT-2 lowers repetition to `35.2%` and achieves the lowest zero-ROUGE rate (`19.0%` vs. Zero-Shot `50.4%`).

### Selected Figures (`figures/`)

| Training Curves | Test Perplexity & BPC | XAI: GPT-2 Attention & Saliency |
| :---: | :---: | :---: |
| ![Training Curves](./figures/04_training_curves_all_models.png) | ![Test PPL & BPC](./figures/05_test_perplexity_and_bpc.png) | ![GPT-2 XAI](./figures/11_xai_gpt2_attention_saliency.png) |

---

## Quick Start & Reproducibility

### 1. Environment Setup (Python `3.12`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# PyTorch for CUDA 12.6 (or standard torch for CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 2. Interactive Live Demo (CLI & Web UI)
```powershell
# Quick 4-model comparison from CLI (set CUDA_VISIBLE_DEVICES="-1" for CPU)
python chat_demo.py --soru "Kargom 5 gündür teslim edilmedi, ne yapmalıyım?"

# Interactive loop or local web UI (http://localhost:7860)
python chat_demo.py
python app_web.py
```

### 3. Reproducing the Full Pipeline (`seed=42`)
```powershell
python -m src.build_dataset
python -m src.preprocessing
python -m src.tokenizer_train
python -c "from src.preprocessing import compute_dataset_statistics; compute_dataset_statistics()"

python -m src.experiments --force
python -m src.ablation
python -m src.train --model all
python -m src.evaluate

python -m src.explainability
python -m src.error_analysis --export-only
# After auditing results/qualitative_evaluation_30.csv & audited_error_cases.json:
python -m src.error_analysis --finalize

python -m src.generate_plots
python report/build_reports.py
pytest -v
```

---

## License
This project is licensed under the [MIT License](./LICENSE).

---

## 🇹🇷 Türkçe

[⬆️ Back to English / İngilizce'ye Dön](#top)

# Önceden Eğitilmiş Türkçe Modellerle İnce Ayar (Fine-Tuning) Tabanlı Chatbot Geliştirme ve Seq2Seq Karşılaştırmalı Başarım Analizi

**Öğrenci:** Seyit Ali Arslan (`240711024`)  
**Bölüm:** Yapay Zeka ve Veri Mühendisliği, Atatürk Üniversitesi  
**Ders:** Deep Learning

Bu depo, Türkçe tek turlu diyalog üretimi için klasik bilgi getirme (**TF-IDF Retrieval**), sıfırdan eğitilmiş dikkat mekanizmalı kodlayıcı-çözücü (**2-Katmanlı Seq2Seq Bi-LSTM + Bahdanau Attention**) ve önceden eğitilmiş dönüştürücü (**`redrussianarmy/gpt2-turkish-cased`** üzerinde **Zero-Shot**, **Full Fine-Tuning** ve **LoRA / PEFT**) paradigmalarını aynı sızıntısız veri bölünmesi, adil metrikler (Token PPL, Word-Level PPL, BPC, BLEU, ROUGE, Distinct-n), kontrollü deneyler, ablasyonlar, açıklanabilirlik (XAI) ve hata analizi çerçevesinde karşılaştırır.

### Teslimatlar ve Rapor Dosyaları

| Belge / Çıktı | Açıklama | Konum |
| :--- | :--- | :--- |
| **Nihai Proje Raporu (PDF / TeX)** | IEEE/akademik biçimli 10–15 sayfalık tam araştırma raporu | [`report/final_report.pdf`](./report/final_report.pdf) · [`report/final_report.tex`](./report/final_report.tex) |
| **Nihai Sunum (PDF / TeX)** | Görsel destekli ve canlı demo ekran görüntülü 16 slaytlık savunma sunumu | [`report/final_presentation.pdf`](./report/final_presentation.pdf) · [`report/final_presentation.tex`](./report/final_presentation.tex) |
| **Çalıştırılmış Keşif & Analiz Defteri** | Tüm çıktıları ve grafikleri gömülü Jupyter defteri | [`notebooks/01_eda_and_results_walkthrough.ipynb`](./notebooks/01_eda_and_results_walkthrough.ipynb) |
| **Google Colab Deney Defteri** | Kontrollü deneyler + ablasyonlar için T4/L4 Colab defteri | [`notebooks/colab_run_experiments_and_ablation.ipynb`](./notebooks/colab_run_experiments_and_ablation.ipynb) |
| **Proje Önerisi (Ön Başvuru)** | Ders dönemi başında teslim edilen orijinal öneri | [`proposal.pdf`](./proposal.pdf) · [`proposal.tex`](./proposal.tex) |

### Veri Kümesi ve Sızıntısız Ön İşleme

7 farklı açık Türkçe diyalog/SFT HuggingFace kaynağından derlenen `100,000` ham diyalog çifti temizlik, Unicode NFC normalizasyonu, uzunluk filtresi (`girdi: 2–35`, `hedef: 2–45` kelime) ve tam/çapraz küme tekilleştirme sonrası `78,268` benzersiz adaya indirilmiş; kaynak oranları korunarak (`stratify=kaynak`, `seed=42`) **`50,000` diyalog çifti** aşağıdaki kesin kümelere ayrılmıştır:

- **Eğitim Kümesi (`data/train.csv`):** `40,000` çift (`%80.0`) — Ortalama girdi `12.62` kelime (medyan `11`), hedef `22.66` kelime (medyan `23`)
- **Doğrulama Kümesi (`data/val.csv`):** `5,000` çift (`%10.0`) — Tüm erken durdurma, hiperparametre seçimi ve ablasyon kararları yalnızca bu kümede alınmıştır
- **Test Kümesi (`data/test.csv`):** `5,000` çift (`%10.0`) — Hiçbir eğitim, tokenizer veya model seçim döngüsünde kullanılmamıştır

- **Tokenizer Sızıntı Koruması:** Bi-LSTM için özel `12,000` sözcüklü Byte-Level BPE (`tokenizer/turkish_bpe_12k.json`) **yalnızca `train.csv`** üzerinde eğitilmiştir (`0.0%` OOV; buna karşılık kelime düzeyi sözlükte `111,481` eğitim kelimesi ve `%4.23` test OOV oranı gözlenmiştir).
- **GPT-2 Sözlük Düzeltmesi:** `redrussianarmy/gpt2-turkish-cased` modellerinde `len(tokenizer) = 50,258` (`eos_token_id = 50,257`) ile model embedding katmanı (`50,257`) arasındaki uyumsuzluk `resize_token_embeddings(len(tokenizer))` ile tüm modüllerde giderilmiştir.

### Önemli Bulgular ve Deney Sonuçları

- Full FT GPT-2 (`Test Loss = 3.2675`, `Word-PPL = 154.19`, `BPC = 0.9386`), Bi-LSTM'e (`5,366.02`, `1.6110`) göre Word-PPL'de **34.8x**, LoRA GPT-2 (`401.22`, yalnızca **`%1.29`** eğitilebilir parametre) ise **13.4x** iyileşme sağlamıştır.
- `3nesdeniz_daily_dialogues` (`n=45`) kaynağındaki şablon benzerliği nedeniyle TF-IDF bu alt kümede `95.87%` ROUGE-L alarak toplam ortalamayı yukarı çekmektedir; diğer tüm alanlarda **Full FT GPT-2** üretken modeller arasında liderdir. Uzun girdilerde (`17+` kelime, `n=98`) Bi-LSTM `9.45%` ROUGE-L'e düşerken Full FT GPT-2 `13.98%` ve LoRA GPT-2 `10.26%` ile üstünlüğünü korumuştur.
- **Ablasyon:** Bi-LSTM'den Bahdanau Attention kaldırıldığında ROUGE-L **%55.1 düştü** (`7.00 -> 3.14`). GPT-2 LoRA'da prompt kayıp maskelemesi (`-100`) kaldırıldığında ROUGE-L `9.30 -> 8.52`'ye geriledi.
- **Nitel Değerlendirme (`N=30`, 1–5 Likert):** Full FT GPT-2 **`3.30 / 5.00`** (Akıcılık `4.00`, Tutarlılık `3.17`, Alaka `2.73`), LoRA GPT-2 `2.49 / 5.00`, Seq2Seq Bi-LSTM `1.89 / 5.00`.
- **Hata Taksonomisi (`N=500`):** LoRA GPT-2 yüksek tekrar eğilimi (`bigram_repeat_rate_pct = 77.8%`, uzunluk oranı `1.42x`) gösterirken Full FT GPT-2 bunu `35.2%`'ye düşürmüş, en düşük sıfır-ROUGE oranını (`19.0%` vs Zero-Shot `50.4%`) elde etmiştir.

*(Tüm sayısal sonuç tabloları yukarıdaki İngilizce bölümde ve [`results/`](./results/) klasöründe eksiksiz yer almaktadır.)*

### Tüm Grafikler (`figures/`)

- [`01_veri_bolumleme_split.png`](./figures/01_veri_bolumleme_split.png) · [`02_kelime_uzunlugu_dagilimi.png`](./figures/02_kelime_uzunlugu_dagilimi.png) · [`03_veri_kaynaklari_dagilimi.png`](./figures/03_veri_kaynaklari_dagilimi.png)
- [`04_training_curves_all_models.png`](./figures/04_training_curves_all_models.png) · [`05_test_perplexity_and_bpc.png`](./figures/05_test_perplexity_and_bpc.png) · [`06_test_bleu_rouge_distinct.png`](./figures/06_test_bleu_rouge_distinct.png)
- [`07_efficiency_params_vram_latency.png`](./figures/07_efficiency_params_vram_latency.png) · [`08_controlled_experiments.png`](./figures/08_controlled_experiments.png) · [`09_ablation_study.png`](./figures/09_ablation_study.png)
- [`10_xai_bilstm_attention.png`](./figures/10_xai_bilstm_attention.png) · [`11_xai_gpt2_attention_saliency.png`](./figures/11_xai_gpt2_attention_saliency.png) · [`12_error_analysis_breakdown.png`](./figures/12_error_analysis_breakdown.png)
- [`13_qualitative_evaluation.png`](./figures/13_qualitative_evaluation.png) · [`14_live_demo_customer_service.png`](./figures/14_live_demo_customer_service.png) · [`15_live_demo_general_knowledge.png`](./figures/15_live_demo_general_knowledge.png)

### Google Colab ve Dizin Yapısı

- Bilgisayar kaynaklarını kullanmadan tek tıkla bulut GPU üzerinde yeniden üretmek için: [`notebooks/colab_full_reproducible_pipeline.ipynb`](./notebooks/colab_full_reproducible_pipeline.ipynb)
- **Öneri Belgesi & LaTeX Notu:** `proposal.tex` başlangıçta sıfırdan Transformer planlamıştı; veri hacmi/kalite ödünleşimi nedeniyle proje bilinçli olarak `redrussianarmy/gpt2-turkish-cased` ince ayarına (Full FT & LoRA) evrilmiştir. Nihai PDF belgeleri `report/build_reports.py` ile dinamik olarak derlenir.
- **Lisans:** [MIT Lisansı](./LICENSE)

```text
turkish-transformer-chatbot/
├── app_web.py / chat_demo.py                   # Yerel HTTP web arayüzü ve CLI 4-model demo
├── proposal.pdf / proposal.tex                 # Ders başlangıcı öneri belgesi
├── requirements.txt                            # Sabitlenmiş bağımlılık sürümleri
├── data/                                       # Stratifiye 40k / 5k / 5k temiz veri + özet JSON
├── tokenizer/                                  # Yalnızca train.csv üzerinde eğitilmiş 12k BPE
├── src/                                        # Veri, eğitim, değerlendirme, deney, ablasyon, XAI, grafik modülleri
├── figures/                                    # 01..13 arası 300 DPI grafikler + 14..15 canlı demo görüntüleri
├── results/                                    # Tüm eğitim, test, XAI, hata, deney ve ablasyon JSON/CSV çıktıları
├── notebooks/                                  # Çalıştırılmış EDA + Google Colab T4/L4 GPU defterleri
├── tests/                                      # Birim testleri (CI üzerinde de otomatik çalışır)
└── report/                                     # build_reports.py, final_report.pdf/.tex, final_presentation.pdf/.tex
```

### Kaynakça
- **Baz Dil Modeli:** [`redrussianarmy/gpt2-turkish-cased`](https://huggingface.co/redrussianarmy/gpt2-turkish-cased)
- **LoRA (PEFT):** Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- **Bahdanau Attention:** Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR 2015.
