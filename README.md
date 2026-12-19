# Önceden Eğitilmiş Türkçe Modellerle İnce Ayar (Fine-Tuning) Tabanlı Chatbot Geliştirme ve Seq2Seq Karşılaştırmalı Başarım Analizi

**Öğrenci:** Seyit Ali Arslan (`240711024`)  
**Bölüm:** Yapay Zeka ve Veri Mühendisliği, Atatürk Üniversitesi  
**Ders:** Deep Learning  

Bu depo, Türkçe tek turlu diyalog üretimi için klasik bilgi getirme (**TF-IDF Retrieval**), sıfırdan eğitilmiş dikkat mekanizmalı kodlayıcı-çözücü (**2-Katmanlı Seq2Seq Bi-LSTM + Bahdanau Attention**) ve önceden eğitilmiş dönüştürücü (**`redrussianarmy/gpt2-turkish-cased`** üzerinde **Zero-Shot**, **Full Fine-Tuning** ve **LoRA / PEFT**) paradigmalarını aynı sızıntısız veri bölünmesi, adil metrikler (Token PPL, Word-Level PPL, BPC, BLEU, ROUGE, Distinct-n), kontrollü deneyler, ablasyonlar, açıklanabilirlik (XAI) ve hata analizi çerçevesinde karşılaştırır.

---

## Teslimatlar ve Rapor Dosyaları

| Belge / Çıktı | Açıklama | Konum |
| :--- | :--- | :--- |
| **Nihai Proje Raporu (PDF / TeX)** | IEEE/akademik biçimli 10–15 sayfalık tam araştırma raporu | [`report/final_report.pdf`](./report/final_report.pdf) · [`report/final_report.tex`](./report/final_report.tex) |
| **Nihai Sunum (PDF / TeX)** | Görsel destekli ve canlı demo ekran görüntülü 16 slaytlık savunma sunumu | [`report/final_presentation.pdf`](./report/final_presentation.pdf) · [`report/final_presentation.tex`](./report/final_presentation.tex) |
| **Çalıştırılmış Keşif & Analiz Defteri** | Tüm çıktıları ve grafikleri gömülü Jupyter defteri | [`notebooks/01_eda_and_results_walkthrough.ipynb`](./notebooks/01_eda_and_results_walkthrough.ipynb) |
| **Google Colab Deney Defteri** | Kontrollü deneyler + ablasyonlar için T4/L4 Colab defteri | [`notebooks/colab_run_experiments_and_ablation.ipynb`](./notebooks/colab_run_experiments_and_ablation.ipynb) |
| **Proje Önerisi (Ön Başvuru)** | Ders dönemi başında teslim edilen orijinal öneri | [`proposal.pdf`](./proposal.pdf) · [`proposal.tex`](./proposal.tex) |

---

## Veri Kümesi ve Sızıntısız Ön İşleme

7 farklı açık Türkçe diyalog/SFT HuggingFace kaynağından derlenen `100,000` ham diyalog çifti temizlik, Unicode NFC normalizasyonu, uzunluk filtresi (`girdi: 2–35`, `hedef: 2–45` kelime) ve tam/çapraz küme tekilleştirme sonrası `78,268` benzersiz adaya indirilmiş; kaynak oranları korunarak (`stratify=kaynak`, `seed=42`) **`50,000` diyalog çifti** aşağıdaki kesin kümelere ayrılmıştır:

- **Eğitim Kümesi (`data/train.csv`):** `40,000` çift (`%80.0`) — Ortalama girdi `12.62` kelime (medyan `11`), hedef `22.66` kelime (medyan `23`)
- **Doğrulama Kümesi (`data/val.csv`):** `5,000` çift (`%10.0`) — Tüm erken durdurma, hiperparametre seçimi ve ablasyon kararları yalnızca bu kümede alınmıştır
- **Test Kümesi (`data/test.csv`):** `5,000` çift (`%10.0`) — Hiçbir eğitim, tokenizer veya model seçim döngüsünde kullanılmamıştır

| # | Veri Kaynağı (HuggingFace ID) | Alan (Domain) | Örnek Sayısı | Oran (%) |
| :-: | :--- | :--- | :---: | :---: |
| 1 | [`Ba2han/Turkish_Chat-1402`](https://huggingface.co/datasets/Ba2han/Turkish_Chat-1402) | Genel Bilgi / Karma SFT | `27,816` | `55.63%` |
| 2 | [`cisimcik/turkish-chat-max-25k`](https://huggingface.co/datasets/cisimcik/turkish-chat-max-25k) | Genel Sohbet | `6,373` | `12.75%` |
| 3 | [`emreseyhan/Turkish-customer-service-conversations`](https://huggingface.co/datasets/emreseyhan/Turkish-customer-service-conversations) | Müşteri Hizmetleri | `5,756` | `11.51%` |
| 4 | [`3nesdeniz/turkish-daily-dialogues-5k`](https://huggingface.co/datasets/3nesdeniz/turkish-daily-dialogues-5k) | Günlük Yaşam Diyaloğu | `4,521` | `9.04%` |
| 5 | [`odmow/turkish-dialogues`](https://huggingface.co/datasets/odmow/turkish-dialogues) | Günlük Konuşma | `2,727` | `5.45%` |
| 6 | [`kilicai/turkish-sft-multi-turn-dialogue-10k`](https://huggingface.co/datasets/kilicai/turkish-sft-multi-turn-dialogue-10k) | Çok Turlu Soru-Cevap | `2,680` | `5.36%` |
| 7 | [`sixfingerdev/chatbot-turkish-dataset-sixfinger-2b`](https://huggingface.co/datasets/sixfingerdev/chatbot-turkish-dataset-sixfinger-2b) | Genel Chatbot SFT | `127` | `0.25%` |

- **Tokenizer Sızıntı Koruması:** Bi-LSTM için özel `12,000` sözcüklü Byte-Level BPE (`tokenizer/turkish_bpe_12k.json`) **yalnızca `train.csv`** üzerinde eğitilmiştir (`0.0%` OOV; buna karşılık kelime düzeyi sözlükte `111,481` eğitim kelimesi ve `%4.23` test OOV oranı gözlenmiştir).
- **GPT-2 Sözlük Düzeltmesi:** `redrussianarmy/gpt2-turkish-cased` modellerinde `len(tokenizer) = 50,258` (`eos_token_id = 50,257`) ile model embedding katmanı (`50,257`) arasındaki uyumsuzluk `resize_token_embeddings(len(tokenizer))` ile tüm eğitim, değerlendirme, ablasyon, XAI ve çıkarım modüllerinde giderilmiştir.

---

## Ana Model Deneysel Sonuçları (Tutulan `test.csv`, N=5,000 NLL / N=500 Üretim)

Ana modeller `NVIDIA GeForce RTX 4060 Laptop GPU` (8 GB VRAM, CUDA 12.6, PyTorch `2.14.1+cu126`, `transformers==5.27.1`, `peft==0.22.0`, `seed=42`) üzerinde eğitilip test edilmiştir:

| Model | Eğitilebilir Parametre | En İyi Epoch / Süre | Peak VRAM | Test Loss ($\downarrow$) | Token PPL ($\downarrow$) | Word PPL ($\downarrow$) | BPC ($\downarrow$) | BLEU-1 / 2 ($\uparrow$) | ROUGE-L ($\uparrow$) | Distinct-2 ($\uparrow$) | Gecikme ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Klasik: TF-IDF Retrieval** | `0` (`50k` terim) | `1.92 sn` | `0 MB` | — | — | — | — | `13.89 / 8.83` | `18.68` | `89.05` | `4.56 ms` |
| **DL Baseline: Seq2Seq Bi-LSTM + Attention** | `23,110,112` (`%100.0`) | Ep `5/7` · `854.0 sn` | `2,409.9 MB` | `4.9681` | `143.76` | `5,366.02` | `1.6110` | `8.61 / 4.42` | `15.61` | `56.97` | `44.33 ms` |
| **Zero-Shot Turkish-GPT-2** | `0` (`124.44M` dondurulmuş) | `0` | `0 MB` | `4.6766` | `107.40` | `1,353.99` | `1.3433` | `4.32 / 1.14` | `3.64` | `54.13` | `654.55 ms` |
| **Model 1: Full Fine-Tuned GPT-2** | `124,440,576` (`%100.0`) | Ep `3/3` · `1,926.2 sn` | `4,818.2 MB` | **`3.2675`** | **`26.25`** | **`154.19`** | **`0.9386`** | `13.34 / 7.38` | `16.70` | `75.96` | `436.25 ms` |
| **Model 2: LoRA / PEFT GPT-2 (`r=16, \alpha=32`)** | **`1,622,016` (`%1.29`)** | Ep `4/4` · `1,951.2 sn` | `3,545.2 MB` | `3.8877` | `48.80` | `401.22` | `1.1167` | `10.55 / 5.02` | `9.89` | `59.82` | `656.96 ms` |

> **Önemli Bulgular:**
> - **Bilgi-kuramsal karşılaştırılabilirlik:** Farklı tokenizer (`12k` BPE vs `50,258` GPT-2 BPE) nedeniyle Token PPL doğrudan kıyaslanamaz; bu nedenle kelime başına düşen perpleksite (**Word-PPL**) ve karakter başına bit (**BPC**) hesaplanmıştır. Full FT GPT-2 (`Word-PPL = 154.19`, `BPC = 0.9386`), Bi-LSTM'e (`5,366.02`, `1.6110`) göre Word-PPL'de **34.8x** ve LoRA GPT-2 (`401.22`) **13.4x** iyileşme sağlamıştır.
> - **Şablon ve uzun girdi analizi:** `3nesdeniz_daily_dialogues` (`n=45`) kaynağındaki şablon benzerliği nedeniyle TF-IDF bu alt kümede `95.87%` ROUGE-L alarak toplam ortalamayı yukarı çekmektedir; diğer tüm alanlarda **Full FT GPT-2** üretken modeller arasında liderdir. Özellikle **uzun girdilerde (`17+` kelime, `n=98`)** Bi-LSTM ROUGE-L'de `9.45%`'e düşerken Full FT GPT-2 `13.98%` ve LoRA GPT-2 `10.26%` ile üstünlüğünü korumuştur.

---

## Kontrollü Deneyler ve Ablasyon Çalışmaları (`N=10,000` Alt Küme, L4 / RTX 4060)

### 1. Kontrollü Hiperparametre Deneyleri (OFAT, LoRA GPT-2, 2 Epoch, `results/controlled_experiments.json`)

İlk 2 koşu (`Exp0_Base`, `Exp1a_LR_5e-5`) RTX 4060 üzerinde, kalan 7 koşu Google Colab (`NVIDIA L4`) üzerinde aynı kod ve `seed=42` ile yürütülmüştür:

| Deney ID | Değiştirilen Faktör | Val Loss ($\downarrow$) | Val Word-PPL ($\downarrow$) | Val BPC ($\downarrow$) | Val BLEU-1 ($\uparrow$) | Val ROUGE-L ($\uparrow$) | Val Distinct-2 | Eğitilebilir Param | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exp0_Base` | Temel (`lr=2e-4, r=16, drop=0.05, len=112`) | `4.0887` | `567.09` | `1.1818` | `10.31` | `9.30` | `76.00` | `1,622,016` (`%1.29`) | `3,498.7 MB` |
| `Exp1a_LR_5e-5` | Öğrenme Oranı: `5e-5` | `4.1961` | `669.90` | `1.2128` | `9.35` | `8.83` | `80.44` | `1,622,016` (`%1.29`) | `3,497.8 MB` |
| `Exp1b_LR_1e-3` | Öğrenme Oranı: `1e-3` | **`3.9959`** | **`491.06`** | **`1.1550`** | `10.26` | **`9.78`** | `73.87` | `1,622,016` (`%1.29`) | `3,749.0 MB` |
| `Exp2a_Rank_4` | LoRA Derecesi: `r=4, alpha=8` | `4.1504` | `624.08` | `1.1996` | `9.43` | `8.75` | `77.67` | `405,504` (`%0.32`) | `3,522.8 MB` |
| `Exp2b_Rank_32` | LoRA Derecesi: `r=32, alpha=64` | `4.0563` | `539.30` | `1.1724` | `9.80` | `8.96` | `74.81` | `3,244,032` (`%2.54`) | `3,571.8 MB` |
| `Exp3a_Drop_0.0` | LoRA Dropout: `0.0` | `4.0877` | `566.26` | `1.1815` | `10.23` | `9.44` | `77.26` | `1,622,016` (`%1.29`) | `3,399.8 MB` |
| `Exp3b_Drop_0.3` | LoRA Dropout: `0.3` | `4.0945` | `572.27` | `1.1835` | `10.21` | `9.35` | `78.62` | `1,622,016` (`%1.29`) | `3,497.4 MB` |
| `Exp4a_Len_64` | Maks. Dizi Uzunluğu: `64` | `4.2539` | `672.06` | `1.2193` | `9.80` | `9.03` | `77.57` | `1,622,016` (`%1.29`) | **`2,314.9 MB`** |
| `Exp4b_Len_160` | Maks. Dizi Uzunluğu: `160` | `4.0804` | `570.62` | `1.1832` | `10.28` | `9.63` | `75.75` | `1,622,016` (`%1.29`) | `4,655.1 MB` |

### 2. Ablasyon Çalışmaları (`results/ablation_results.json`)

| Grup | Ablasyon ID | Değişiklik | Val Loss ($\downarrow$) | Val Word-PPL ($\downarrow$) | Val ROUGE-L ($\uparrow$) | Yorum |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Grup A (Bi-LSTM, 3 Ep)** | `BiLSTM_Full` | Tam mimari (Bi-LSTM + Bahdanau + Dropout `0.2`) | `6.6590` | `104,434.15` | **`7.00`** | En yüksek üretim ROUGE-L (`7.00`) |
| **Grup A (Bi-LSTM, 3 Ep)** | `BiLSTM_NoAttn` | Bahdanau Attention kaldırıldı | `6.8637` | `148,959.61` | `3.14` | Dikkat kalkınca ROUGE-L **%55.1 düştü** |
| **Grup A (Bi-LSTM, 3 Ep)** | `BiLSTM_NoDrop` | Dropout=`0.0` (düzenlileştirme yok) | **`6.5779`** | **`90,710.76`** | `6.29` | 3 epoch'ta daha düşük kayıp ancak üretim `6.29`'a indi |
| **Grup A (Bi-LSTM, 3 Ep)** | `LSTM_Uni_NoAttn` | Tek yönlü LSTM + Attention yok | `6.8337` | `141,407.67` | `4.87` | Çift yönlülük ve dikkat eksikliği belirgin kayıp üretti |
| **Grup B (GPT-2, 2 Ep)** | `GPT2_ZeroShot` | Ön eğitimli baz model (adaptasyon yok) | `4.6721` | `1,401.50` | `4.05` | Diyalog biçimine uymuyor (`ROUGE-L=4.05`) |
| **Grup B (GPT-2, 2 Ep)** | `GPT2_LoRA_Full` | Tam LoRA (`c_attn+c_proj`) + Prompt Masking | **`4.0887`** | **`567.09`** | **`9.30`** | En düşük kayıp ve en yüksek ROUGE-L |
| **Grup B (GPT-2, 2 Ep)** | `GPT2_LoRA_NoPromptMask` | Prompt kayıp maskelemesi (`-100`) kaldırıldı | `4.1167` | `592.30` | `8.52` | Prompt ezberlemesi hedef doğruluğunu düşürdü |
| **Grup B (GPT-2, 2 Ep)** | `GPT2_LoRA_AttnOnly` | Yalnızca `c_attn` hedef modülü (`589,824` param) | `4.1413` | `615.30` | `9.15` | `c_proj` çıkarılınca kapasite azaldı |

---

## Açıklanabilirlik (XAI) ve Hata Analizi

- **XAI (`src/explainability.py` -> `results/xai_summary.json`):** İki gerçek test sorusu üzerinde **Bi-LSTM Bahdanau dikkat matrisi**, **GPT-2 son katman ortalama öz-dikkat haritası** ve **Gradient $\times$ Input girdi kanıtı duyarlılığı** çıkarılmıştır. Örneğin *"Türkiye'nin gri listeden çıkarılmasını sağlamak için alması gereken temel adımlar nelerdir?"* sorusunda Full FT GPT-2 sırasıyla `gri` (`0.2144`), `listeden` (`0.1764`), `çıkarılmasını` (`0.1670`) ve `adımlar` (`0.1221`) tokenlarına odaklanırken; Bi-LSTM parçalanmış ek tokenlarına (`ri` `0.1859`) daha fazla ağırlık dağıtmıştır.
- **Nitel Değerlendirme (`results/qualitative_evaluation_30.csv`, 1–5 Likert, `N=30` diyalog):**
  - **Model 1: Full FT GPT-2:** Akıcılık **`4.00`**, Tutarlılık **`3.17`**, Alaka Düzeyi **`2.73`**, Genel **`3.30 / 5.00`**
  - **Model 2: LoRA GPT-2:** Akıcılık `2.93`, Tutarlılık `2.30`, Alaka Düzeyi `2.23`, Genel `2.49 / 5.00`
  - **DL Baseline: Seq2Seq Bi-LSTM:** Akıcılık `2.07`, Tutarlılık `1.80`, Alaka Düzeyi `1.80`, Genel `1.89 / 5.00`
- **Hata Taksonomisi (`N=500`):** LoRA GPT-2 yüksek tekrar eğilimi (`bigram_repeat_rate_pct = 77.8%`, ortalama uzunluk oranı `1.42x`) gösterirken Full FT GPT-2 bunu `35.2%`'ye düşürmüş, en düşük sıfır-ROUGE oranını (`19.0%` vs Zero-Shot `50.4%`) elde etmiştir.

---

## Yeniden Üretilebilirlik (Kurulum ve Çalıştırma)

### 1. Ortam Kurulumu (Python `3.12.16`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CUDA 12.6 GPU için PyTorch (veya CPU için standart torch)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 2. Tüm Boru Hattını Adım Adım Yeniden Çalıştırma (`seed=42`)
```powershell
# 1) 7 Hugging Face kaynağından bağlamı tam ham çiftleri derleme, sızıntısız grup-stratifiye bölme ve BPE 12k tokenizer eğitimi
python -m src.build_dataset
python -m src.preprocessing
python -m src.tokenizer_train
python -c "from src.preprocessing import compute_dataset_statistics; compute_dataset_statistics()"

# 2) Kontrollü deneyler (9 OFAT koşusu, kazanan ayar otomatik kaydedilir) ve ablasyon (4 Grup A + 5 Grup B, FrozenEOS dahil)
python -m src.experiments --force
python -m src.ablation

# 3) Ana modellerin eğitimi (yalnızca train.csv + val.csv; LoRA otomatik olarak kontrollü deney kazananını kullanır)
python -m src.train --model all

# 4) Tutulan test kümesi değerlendirmesi (özdeş Beam=2 decoding, Word-PPL, BPC, ROUGE, BERTScore-F1, bootstrap anlamlılık)
python -m src.evaluate

# 5) Açıklanabilirlik (XAI — 6 bağlamı tam soru) ve hata analizi
python -m src.explainability
python -m src.error_analysis --export-only
# (results/qualitative_evaluation_30.csv ve audited_error_cases.json denetlendikten sonra:)
python -m src.error_analysis --finalize

# 6) 13 adet 300 DPI Türkçe grafik üretimi ve rapor/sunum PDF derlemesi
python -m src.generate_plots
python report/build_reports.py

# 7) Birim testleri (CI üzerinde de otomatik çalışır)
pytest -v
```

> **Google Colab GPU Tek Tık Yeniden Üretim:** Bilgisayardaki CPU/GPU kaynaklarını kullanmadan tüm boru hattını tek bir bulut GPU'da çalıştırmak için [`notebooks/colab_full_reproducible_pipeline.ipynb`](./notebooks/colab_full_reproducible_pipeline.ipynb) defterini açabilirsiniz.

> **Öneri Belgesi & LaTeX Notu:** `proposal.tex` başlangıçta sıfırdan Transformer planlamıştı; veri hacmi/kalite ödünleşimi nedeniyle proje bilinçli olarak önceden eğitilmiş `redrussianarmy/gpt2-turkish-cased` ince ayarına (Full FT & LoRA) evrilmiştir. `report/final_report.tex` ve `report/final_presentation.tex` Overleaf uyumlu özlü özet kaynaklardır; tüm grafik ve tabloları içeren nihai PDF belgeleri `report/build_reports.py` ile dinamik olarak derlenir.

> **Lisans:** Bu proje [MIT Lisansı](./LICENSE) ile lisanslanmıştır.

### 3. Etkileşimli Canlı Demo (CLI ve Web Arayüzü)
```powershell
# Komut satırından hızlı 4-model karşılaştırma testi (CPU zorlamak için CUDA_VISIBLE_DEVICES="-1")
python chat_demo.py --soru "Kargom 5 gündür teslim edilmedi, ne yapmalıyım?"

# Etkileşimli döngü veya yerel web arayüzü (http://localhost:7860)
python chat_demo.py
python app_web.py
```

---

## Proje Dizin Yapısı

```text
turkish-transformer-chatbot/
├── app_web.py                                  # Yerel HTTP web arayüzü başlatıcı
├── chat_demo.py                                # CLI 4-model etkileşimli demo
├── proposal.pdf / proposal.tex                 # Ders başlangıcı öneri belgesi (değiştirilmedi)
├── requirements.txt                            # Sabitlenmiş bağımlılık sürümleri
├── data/
│   ├── train.csv / val.csv / test.csv          # Stratifiye 40,000 / 5,000 / 5,000 temiz veri
│   └── preprocessing_summary.json              # Kaynak, uzunluk, OOV ve token istatistikleri
├── tokenizer/
│   ├── turkish_bpe_12k.json                    # Yalnızca train.csv üzerinde eğitilmiş 12k BPE
│   └── tokenizer_config.json
├── src/
│   ├── build_dataset.py / preprocessing.py     # Veri toplama, NFC temizleme ve sızıntısız bölme
│   ├── tokenizer_train.py                      # BPE 12k tokenizer eğitimi
│   ├── dataset.py / model.py / train.py        # PyTorch veri yükleyiciler, modeller ve eğitim döngüsü
│   ├── evaluate.py                             # Tutulan test kümesi NLL, PPL/BPC, üretim ve gecikme ölçümü
│   ├── experiments.py / ablation.py            # 9 kontrollü OFAT deney + 8 ablasyon çalışması
│   ├── explainability.py / error_analysis.py   # Bahdanau/GPT-2 dikkat, Grad×Input XAI ve hata analizi
│   ├── generate_plots.py                       # 13 adet 300 DPI görselleştirme üreticisi
│   ├── inference.py / app_web.py / utils.py    # Çıkarım, web sunucusu ve tohum/ortam yardımcıları
├── figures/                                    # 01..13 arası 300 DPI grafikler + 14..15 canlı demo görüntüleri
├── results/                                    # Tüm eğitim, test, XAI, hata, deney ve ablasyon JSON/CSV çıktıları
├── notebooks/
│   ├── 01_eda_and_results_walkthrough.ipynb    # Çalıştırılmış EDA ve deneysel sonuç defteri
│   └── colab_run_experiments_and_ablation.ipynb# Google Colab T4/L4 GPU defteri
└── report/
    ├── build_reports.py                        # Sonuç JSON'larından TeX ve PDF derleyici
    ├── final_report.pdf / final_report.tex     # Nihai akademik rapor
    └── final_presentation.pdf / final_presentation.tex # 16 slaytlık savunma sunumu
```

---

## Kaynakça
- **Baz Dil Modeli:** [`redrussianarmy/gpt2-turkish-cased`](https://huggingface.co/redrussianarmy/gpt2-turkish-cased)
- **LoRA (PEFT):** Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- **Bahdanau Attention:** Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR 2015.
- **Veri Kaynakları:** Yukarıdaki tabloda listelenen 7 açık Türkçe HuggingFace diyalog veri kümesi (`seed=42` ile stratifiye tekilleştirilmiş).
