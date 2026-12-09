# colab-runtime: t4
# %% [markdown]
# # Türkçe RAG Cevaplarında Halüsinasyon Tespiti
#
# **BİL482 Doğal Dil İşleme Dönem Projesi, İstanbul Medeniyet Üniversitesi, Güz 2026**
# İshak Türk · 23120205003 · [GitHub deposu](https://github.com/ishakturk/Turkish-RAG-Hallucination-Detector)
# · [Hugging Face modeli](https://huggingface.co/ishakturk/turkish-rag-hallucination-detector)
#
# Bir RAG sistemi soruyu bulunan belgelere (bağlam) bakarak cevaplar. Cevap, bağlamda desteklenmeyen bir bilgi
# içeriyorsa (gerçek dünyada doğru olsa bile) **halüsinasyon** vardır. Bu projede Türkçe cevaplardaki
# desteklenmeyen kısımları kelime düzeyinde işaretleyen küçük bir encoder modeli eğitildi, mevcut bütün Türkçe
# dedektörlerle aynı kurallarla karşılaştırıldı ve hepsi doğrudan Türkçe yazılmış yeni bir test setinde denendi.
#
# **Bu notebook ne yapar?**
#
# | Mod | Ortam | Adımlar |
# |---|---|---|
# | `quick` (varsayılan) | ücretsiz Colab T4, ~10 dk | 1 · veri özeti → 2 · kayıtlı sonuçlardan tüm tablo ve grafikler → 3 · özgün Türkçe test sonuçlarının kayıtlı tahminlerden **yeniden hesaplanması** → 4 · yayınlanan modelin örnekler ve tüm özgün test seti üzerinde canlı çalıştırılması |
# | `full` | L4/A100, ~2 saat | `quick` adımlarına ek olarak 5 · nihai modeli (R2, seed 42) sıfırdan eğitir, klasik yöntemleri yeniden kurar ve nihai testte değerlendirir |
#
# `notebooks/` klasöründeki numaralı notebook'lar (00–11) kayıtlı sonuçları üreten asıl deney notebook'larıdır;
# her biri Colab'de bir kez çalıştırıldı. Bu notebook onların `results/` klasöründeki çıktılarını okur ve kontrol eder.
# **Çalıştırma:** Çalışma zamanı → Tümünü çalıştır. Herhangi bir API anahtarı veya Drive erişimi gerekmez;
# kod ve veri GitHub'dan, model Hugging Face'ten otomatik indirilir.

# %%
MODE = "quick"          # "quick" (hızlı) veya "full" (modeli yeniden eğitir)
MODEL_REPO = "ishakturk/turkish-rag-hallucination-detector"   # yayınlanan nihai model (notebook 11)

# %% [markdown]
# ## 0 · Kurulum
# Colab'de depoyu klonlar ve proje paketini (`hdtr`) kurar. Veri dosyaları depoyla birlikte gelir.

# %%
import os, subprocess, sys

REPO_URL = "https://github.com/ishakturk/Turkish-RAG-Hallucination-Detector.git"
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_DIR = "/content/Turkish-RAG-Hallucination-Detector"
    if not os.path.exists(REPO_DIR):
        subprocess.run(["git", "clone", "-q", "--depth", "1", REPO_URL, REPO_DIR], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{REPO_DIR}[colab]"], check=True)
else:   # yerel bir kopyadan çalıştırılıyorsa
    REPO_DIR = os.environ.get("HDTR_REPO_DIR") or os.path.abspath(".." if os.path.basename(os.getcwd()) == "notebooks" else ".")
sys.path.insert(0, f"{REPO_DIR}/src")
OUT_DIR = os.path.join(REPO_DIR, "main_outputs")   # tablo ve grafiklerin yazılacağı klasör
os.makedirs(OUT_DIR, exist_ok=True)

import json
import numpy as np
import pandas as pd
from IPython.display import HTML, Image, Markdown, display

from hdtr import figures as F
from hdtr import reproduce as R
from hdtr.postprocess import char_probs_to_spans

pd.set_option("display.max_colwidth", 80)

# Grafik ve tablolarda Türkçe etiketler (rapordaki adlarla aynı)
F.TEXT_TR.update({"seed {}": "seed {}", "Epoch": "Epoch", "Training loss": "Eğitim kaybı (loss)"})
F.NAMES_TR.update({"krlabs_v2_mmbert_zeroshot": "KR Labs v2 (zero-shot)"})
COLS_TR = {"System": "Sistem", "Kind": "Tür", "Seeds": "Seed sayısı", "Example F1": "Örnek F1",
           "Ex. F1 95% CI": "Örnek F1 %95 GA", "Span F1": "Span F1", "Span F1 95% CI": "Span F1 %95 GA",
           "Word F1": "Kelime F1", "Ex. AUROC": "Örnek AUROC", "Word AUROC": "Kelime AUROC",
           "AUROC 95% CI": "AUROC %95 GA", "Precision": "Precision", "Recall": "Recall",
           "Q": "Soru", "Comparison": "Karşılaştırma (a − b)", "Metric": "Metrik", "Difference": "Fark",
           "CI low": "GA alt", "CI high": "GA üst", "Role": "Rol"}
KIND_TR = {"ours": "bu çalışma", "existing": "mevcut", "classical": "klasik"}
TASK_TR = {"QA": "Soru-cevap", "Data2txt": "Veriden metin", "Summary": "Özetleme"}

def table_tr(path):
    """Raporun tablolarını Türkçe sütun adlarıyla okur."""
    df = pd.read_csv(path).rename(columns=COLS_TR)
    if "Tür" in df:
        df["Tür"] = df["Tür"].map(KIND_TR).fillna(df["Tür"])
    return df

def load_result(name):
    with open(f"{REPO_DIR}/results/{name}", encoding="utf-8") as f:
        return json.load(f)

# Deney notebook'larının kayıtlı sonuçları: eğitim, dondurulmuş eşikler, nihai test, özgün Türkçe test
train_res, frozen, final_res, native_res = (load_result(n) for n in
    ("06_train.json", "07_thresholds.json", "08_final_test.json", "10_native_test.json"))
systems = frozen["systems"]   # her sistem ve geliştirme kümesinde seçilip dondurulan eşikleri (tau_example, tau_span)
print("mod:", MODE, "| sistem sayısı:", len(systems), "| nihai model:", final_res["decisions"]["final_model"].upper())

# %% [markdown]
# ## 1 · Veri
#
# **RAGTruth-TR**, İngilizce RAGTruth veri setinin makine çevirisiyle elde edilmiş Türkçe sürümüdür: 6 farklı LLM'in
# 2.965 kaynak (soru-cevap, veriden metin, özetleme) için yazdığı 17.790 cevap ve cevaplardaki halüsinasyonlu
# karakter aralıkları. Her cevabın hangi kaynağa ait olduğu İngilizce aslıyla hizalanarak bulundu ve veri
# **kaynağa göre** bölündü; böylece aynı bağlam iki farklı kümede yer almaz (sızıntı olmaz). Eşikler ve bütün model
# seçimleri **geliştirme (dev)** kümesinde yapıldı; **nihai test** yalnızca bir kez değerlendirildi.
#
# **Özgün Türkçe test seti** bu projede hazırlandı: Türkçe Vikipedi ve Türk hukuk metinlerinden bağlamlar, bir kısmı
# bağlamın sadece bir bölümünü cevaplayacak şekilde yeniden yazılmış sorular ve Qwen3-8B ile DeepSeek'in doğrudan
# Türkçe yazdığı cevaplar. Etiketler iki ayrı LLM etiketleme geçişinden geldi; anlaşmazlıklar elle çözüldü ve 50 satır
# insan tarafından kontrol edildi.

# %%
# splits.json: her kümedeki RAGTruth-TR satır numaraları (kaynağa göre gruplu, bağlam paylaşılmaz)
with open(f"{REPO_DIR}/data/splits.json") as f:
    splits = json.load(f)
SPLIT_TR = {"train": "eğitim", "validation": "doğrulama", "dev": "geliştirme", "test": "nihai test"}
sizes = {k: len(v) for k, v in splits.items() if isinstance(v, list)}
display(pd.DataFrame({"cevap sayısı": {SPLIT_TR.get(k.replace("_clean", ""), k) + (" (temiz)" if k.endswith("_clean") else ""): v
                                       for k, v in sizes.items()}}).T)

# Özgün Türkçe test seti: her satır bir cevap, etiketi ve halüsinasyonlu aralıkları
native_path, preds_path = f"{REPO_DIR}/{R.NATIVE_FILE}", f"{REPO_DIR}/{R.NATIVE_PREDICTIONS}"
native = R.load_native_test(native_path) if os.path.exists(native_path) else None
if native is None:
    print("data/native_test.jsonl bu kopyada yok (notebook 11 ekler).")
else:
    counts = native.groupby(["domain", "generator", "question_type"])["label"].agg(**{"halüsinasyonlu": "sum", "cevap": "count"})
    counts.index.names = ["alan", "üreten model", "soru tipi"]
    display(counts)
    print(f"{len(native)} cevap, {native['label'].sum()} halüsinasyonlu (%{native['label'].mean() * 100:.0f}), "
          f"{sum(len(s) for s in native['spans'])} altın span")

# %% [markdown]
# ### Bir cevap nasıl puanlanır?
# Model, cevabın her karakteri için "desteklenmiyor" olasılığı verir. Bir kelimenin en yüksek karakter olasılığı
# τ eşiğine ulaşırsa kelimenin tamamı işaretlenir; aralarında yalnızca kısa bir kelime olan işaretli kelimeler tek
# bir span'de birleşir. Türkçe ekler kelimesinden ayrılmaz: aşağıda *"Ocak'a"* kelimesinde sadece *-a* ekinin
# olasılığı yüksek, ama işaretlenen şey her zaman kelimenin tamamıdır, ek tek başına asla. Olasılıklar kuralı
# göstermek için elle verilmiştir (gerçek model çıktısı değildir).

# %%
answer = "Fuar 3 Ocak'a kadar açık kalacak ve 2019'da kuruldu."
# elle verilen karakter olasılıkları: "2019'da" ve "kuruldu" yüksek, "Ocak'a" düşük (sadece ekin bir karakteri yüksek)
probs = np.zeros(len(answer), dtype=np.float32)
for word, p in (("2019'da", 0.92), ("kuruldu", 0.81), ("Ocak'a", 0.3)):
    k = answer.index(word)
    probs[k:k + len(word)] = p
probs[answer.index("'a") + 1] = 0.6          # sadece ek karakteri yüksek
for tau in (0.5, 0.7):
    spans = char_probs_to_spans(answer, probs, tau)
    print(f"τ = {tau}:", [s["text"] for s in spans])
    display(HTML(R.highlight_html(answer, spans)))

# %% [markdown]
# ## 2 · Çeviri nihai testteki sonuçlar
# Bu bölümdeki her şey 06–10 numaralı notebook'ların kayıtlı sonuç dosyalarından yeniden üretilir (model çalıştırılmaz).
# Bu çalışmanın modelleri üç seed'in ortalamasıdır (± standart sapma); köşeli parantezler kaynakları yeniden
# örnekleyen bootstrap ile hesaplanan %95 güven aralıklarıdır (GA).

# %%
# raporun bütün tablolarını (CSV) ve grafiklerini (PNG/PDF) main_outputs/figures klasörüne yazar
paths = F.build_all(train_res, frozen, final_res, f"{OUT_DIR}/figures", native=native_res, lang="tr")
F.set_language("tr")     # bu notebook'ta üretilen diğer grafikler de Türkçe olsun
tables = f"{OUT_DIR}/figures"
display(Markdown("**Tablo 1 · Nihai test (2.160 cevap), geliştirme kümesinde dondurulmuş eşiklerle**"))
display(table_tr(f"{tables}/table1_main.csv").set_index("Sistem"))
display(Image(f"{tables}/fig1_main_results.png"))

# %% [markdown]
# **Önceden kaydedilen karşılaştırmalar.** Q1 (nihai model ile geliştirme kümesinde seçilen en iyi mevcut dedektör)
# tek doğrulayıcı testtir: %95 güven aralığının tamamı sıfırın üstündeyse model "daha iyi" sayılır.
# Q2–Q5'te her seferinde tek bir şey değişir (temel model, halüsinasyon ön eğitimi, eğitim tarifi, veri artırma).

# %%
comp = table_tr(f"{tables}/table3_q1_q5.csv")
comp["Karşılaştırma (a − b)"] = comp["Soru"].map(F.Q_LABELS_TR)
comp["Metrik"] = comp["Metrik"].map({"Example F1": "Örnek F1", "Span F1": "Span F1"})
comp["Rol"] = comp["Rol"].map({"primary": "ana (doğrulayıcı)", "secondary": "ikincil"})
display(comp)
display(Image(f"{tables}/fig2_q1_q5_forest.png"))
verdict = final_res["q1"]["verdict"]
display(pd.DataFrame({("Örnek F1" if m == "example_f1" else "Span F1"):
                      {"fark": round(v["diff"], 3), "%95 GA": f"[{v['ci'][0]:.3f}; {v['ci'][1]:.3f}]",
                       "daha iyi mi?": "evet" if v["better"] else "hayır",
                       "her seed'de p<0,05": "evet" if v["robust_all_seeds_p<0.05"] else "hayır"}
                      for m, v in verdict.items()}).T)

# %%
display(Markdown("**Görev bazında sonuçlar** (özetleme her sistem için en zor görev)"))
per_task = pd.read_csv(f"{tables}/table2_per_task.csv")
per_task.columns = ["Sistem"] + [f"{TASK_TR[c.split()[0]]} {'örnek' if ' ex. ' in c else 'span'} F1" for c in per_task.columns[1:]]
display(per_task.set_index("Sistem"))
display(Image(f"{tables}/fig3_span_f1_per_task.png"))
display(Markdown("**Eşik seçimi:** geliştirme kümesinde eşiğe göre F1; noktalar her sistem için seçilip dondurulan eşik."))
display(Image(f"{tables}/fig4_threshold_curves.png"))

# %% [markdown]
# **Eğitim eğrileri.** Birinci grafik: eğitim kaybı (loss, hareketli ortalama, her çizgi bir seed). İkinci grafik:
# her yarım epoch'ta ölçülen doğrulama kelime F1'i. Early stopping en iyi checkpoint'i tuttu ve iki ölçüm boyunca
# iyileşme olmayınca eğitimi durdurdu. Veri dengesiz olduğu için (karakterlerin ~%5'i pozitif) accuracy yerine F1 izlendi.

# %%
display(Image(f"{tables}/fig8_loss_curves.png"))
display(Image(f"{tables}/fig5_training_curves.png"))

# %% [markdown]
# ## 3 · Özgün Türkçe test seti: kayıtlı tahminlerden yeniden hesaplama
# `data/native_predictions.npz`, her çalıştırmanın 184 özgün cevap için ürettiği karakter olasılıklarını içerir
# (notebook 10). Bunlar dondurulmuş eşiklerle yeniden puanlandığında `results/10_native_test.json` dosyasındaki
# sayıların birebir aynısı çıkmalıdır.

# %%
if native is None or not os.path.exists(preds_path):
    print("Özgün test dosyaları bu kopyada yok; sadece kayıtlı tablo gösteriliyor.")
else:
    native_probs = R.load_native_predictions(preds_path, native)
    rescored = R.rescore(native, native_probs, systems)
    check = R.compare_with_saved(rescored, native_res)
    print(f"{len(native_probs)} çalıştırma yeniden puanlandı | kayıtlı sonuçlardan en büyük fark: {check['abs_diff'].max():.2e}")
    assert check["abs_diff"].max() < 1e-9      # sonuçlar birebir aynı olmalı
display(Markdown("**Özgün Türkçe test (184 cevap, 47 halüsinasyonlu)**: betimsel analiz, GA bağlamları yeniden örnekler"))
display(table_tr(f"{tables}/table4_native.csv").set_index("Sistem"))
display(Image(f"{tables}/fig7_native_rates.png"))
display(Image(f"{tables}/fig6_translated_vs_native.png"))

# %% [markdown]
# ### Confusion matrix (cevap düzeyinde)
# Dedektör, dondurulmuş τ_örnek eşiğinde en az bir span işaretlerse cevap "halüsinasyonlu" sayılır. Nihai testteki
# sayılar kayıtlı örnek precision ve recall değerlerinden geri hesaplanır (2.160 test tahmini depoda saklanmıyor);
# özgün testteki sayılar kayıtlı tahminlerden doğrudan hesaplanır.

# %%
o = final_res["per_run"][R.RELEASE_RUN]["full"]["tuned"]["overall"]
n_pos = R.final_test_positives(final_res)          # nihai testte 738 halüsinasyonlu cevap
cms = {"Çeviri test · R2 (yayınlanan)": R.confusion_from_rates(o["n"], o["example_p"], o["example_r"], n_pos)}
if native is not None and os.path.exists(preds_path):
    for run, title in ((R.RELEASE_RUN, "Özgün test · R2 (yayınlanan)"), ("r4_mmbert_s42", "Özgün test · R4 (seed 42)")):
        cms[title] = R.example_confusion(native, native_probs[run], systems[run]["tau_example"])
F.save(F.confusion_matrices(cms), tables, "fig9_confusion")
display(Image(f"{tables}/fig9_confusion.png"))
for title, cm in cms.items():
    (tn, fp), (fn, tp) = cm
    print(f"{title}: precision {tp / (tp + fp):.3f}, recall {tp / (tp + fn):.3f}, accuracy {(tp + tn) / cm.sum():.3f}")

# %% [markdown]
# **Özgün test sonuçlarının yorumu.** Eğitilen bütün dedektörler doğal Türkçe cevaplarda ciddi şekilde düşüyor
# (nihai model: örnek F1 0,766 → 0,458). Model hâlâ isabetli (işaretlediği şey genellikle gerçekten hata) ama
# halüsinasyonların sadece üçte birini buluyor. Buradaki hatalar kısa ve ince: yakındaki bir tarihten çıkarılan bir yıl
# ya da bağlamda olmayan doğru bir bilgi gibi. Doğal Türkçe veriyle eğitim (R4) farkı en çok kapatan adım. Halüsinasyonların
# çoğu Qwen3-8B'nin, bağlamın sadece kısmen cevapladığı sorulara verdiği cevaplardan geliyor; set en çok bu tür hatayı ölçüyor.

# %% [markdown]
# ## 4 · Yayınlanan model, canlı
# Nihai modeli (R2, mmBERT-base, `r2_mmbert_s42` çalıştırması) Hugging Face'ten indirir ve önce birkaç özgün örnek
# üzerinde (kırmızı: modelin tahmini, altı çizili: altın etiket), sonra bütün özgün test setinde çalıştırır.

# %%
model = tok = None
if MODEL_REPO is None:
    print("MODEL_REPO ayarlı değil; canlı bölüm atlanıyor.")
else:
    import torch
    from hdtr.infer import load_detector, predict_many
    on_gpu = torch.cuda.is_available()
    native_bf16 = on_gpu and torch.cuda.get_device_capability()[0] >= 8      # T4'te yerel bf16 yok
    tau = systems[R.RELEASE_RUN]     # yayınlanan modelin dondurulmuş eşikleri
    hf_token = None
    if IN_COLAB:   # isteğe bağlı: sadece model deposu gizliyken gerekir
        from google.colab import userdata
        try:
            hf_token = userdata.get("HF_TOKEN")
        except Exception:
            pass
    try:
        tok, model = load_detector(MODEL_REPO, dtype=torch.bfloat16 if native_bf16 else torch.float32,
                                   **({"token": hf_token} if hf_token else {}))
        print("yüklendi:", MODEL_REPO, "| eşikler:", {k: tau[k] for k in ("tau_example", "tau_span")},
              "| cihaz:", next(model.parameters()).device)
    except Exception as exc:   # örn. internet yok
        print(f"{MODEL_REPO} indirilemedi ({type(exc).__name__}); canlı bölüm atlanıyor.")

# %%
# Özgün test setinden beş örnek: soru, cevap ve modelin işaretlediği kısımlar
EXAMPLES = ["wiki-01711", "wiki-03395", "wiki-00490", "legal-0082", "legal-0190"]
GEN_TR = {"qwen": "Qwen3-8B", "deepseek": "DeepSeek"}
QT_TR = {"partial": "kısmen cevaplanabilir soru", "original": "özgün soru"}
if model is not None and native is not None:
    for i in EXAMPLES:
        r = native.loc[i]
        out = R.detect(model, tok, r["question"], r["passages"], r["answer"], tau["tau_span"], prompt=r["prompt"])
        display(HTML(f"<p><b>{i}</b> · {GEN_TR[r['generator']]} · {QT_TR[r['question_type']]}<br><i>{r['question']}</i><br>"
                     f"{R.highlight_html(r['answer'], out['spans'], r['spans'])}<br>"
                     f"<small>en yüksek olasılık: {out['max_prob']:.2f}</small></p>"))

# %% [markdown]
# ### Embedding analizi (t-SNE)
# Model, cevaptaki her token için bağlama göre değişen bir vektör üretir (son gizli katman, 768 boyut); üstteki lineer
# katman bu vektörü halüsinasyon olasılığına çevirir. Aşağıda özgün test setindeki cevap token'larının vektörleri t-SNE
# ile iki boyuta indirildi: solda gerçek etikete, sağda modelin verdiği olasılığa göre renklendirildi. İki sınıf da
# görünsün diye desteklenen token'lardan rastgele 3.000 tanesi alındı.

# %%
if model is not None and native is not None:
    import torch
    from sklearn.manifold import TSNE
    from hdtr.labels import char_mask, encode_example

    vectors, gold, prob = [], [], []
    for prompt, answer, spans in zip(native["prompt"], native["answer"], native["labels"]):
        enc = encode_example(tok, prompt, answer, (), 4096)        # dedektörle aynı girdi: [CLS] istem [SEP] cevap [SEP]
        ids = torch.tensor([enc["input_ids"]], device=model.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=native_bf16):
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True)
        hidden = out.hidden_states[-1][0].float().cpu().numpy()   # son katman vektörleri
        p_tok = out.logits[0].float().softmax(-1)[:, 1].cpu().numpy()
        mask = char_mask(len(answer), spans)                        # altın etiketteki halüsinasyonlu karakterler
        for k, off in enumerate(enc["answer_offsets"]):             # sadece cevap token'ları
            if off is None or off[1] <= off[0] or not answer[off[0]:off[1]].strip():
                continue
            vectors.append(hidden[k]); gold.append(bool(mask[off[0]:off[1]].any())); prob.append(float(p_tok[k]))
    vectors, gold, prob = np.array(vectors), np.array(gold), np.array(prob)
    rng = np.random.default_rng(0)
    keep = np.concatenate([np.flatnonzero(gold),
                           rng.choice(np.flatnonzero(~gold), min(3000, (~gold).sum()), replace=False)])
    xy = TSNE(n_components=2, init="pca", perplexity=30, random_state=0).fit_transform(vectors[keep])
    print(f"{len(vectors)} cevap token'ı, {gold.sum()} tanesi altın span içinde; grafikte {len(keep)} token")

    plt = F._plt()                      # diğer grafiklerle aynı stil
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.2))
    g = gold[keep]
    axes[0].scatter(*xy[~g].T, s=3, c="#b8b7b2", alpha=0.5, label="desteklenen (gerçek)")
    axes[0].scatter(*xy[g].T, s=5, c=F.SLOTS[1], alpha=0.8, label="halüsinasyonlu (gerçek)")
    axes[0].legend(frameon=False, markerscale=3)
    sc = axes[1].scatter(*xy.T, s=3, c=prob[keep], cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(sc, ax=axes[1], label="model olasılığı")
    for ax, title in zip(axes, ("Gerçek etiket", "Modelin olasılığı")):
        ax.set_title(title, loc="left"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.tight_layout()
    F.save(fig, tables, "fig10_tsne")
    plt.close(fig)
    display(Image(f"{tables}/fig10_tsne.png"))

# %% [markdown]
# **Yorum:** Modelin emin olduğu hatalar (sağda koyu mavi) ayrı bir küme oluşturuyor ve gerçekten halüsinasyonlu.
# Ama turuncu noktaların çoğu desteklenen token'ların arasına dağılmış; model bunları ayıramıyor. Bu, confusion
# matrix'teki düşük recall'un görsel açıklaması.
#
# **İndirilen modelle bütün özgün test seti.** Eşikler ve puanlama notebook 10 ile aynı. GPU'da bf16 ile sonuçlar kayıtlı
# çalıştırmayla çok yakın olmalı; float32'de (T4, CPU) çok küçük farklar olabilir.

# %%
if model is not None and native is not None:
    import torch
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=native_bf16):
        live_probs, timing = predict_many(model, tok, zip(native["prompt"], native["answer"]), max_length=4096)
    live = R.rescore(native, {R.RELEASE_RUN: live_probs}, systems)["per_run"][R.RELEASE_RUN]["tuned"]["overall"]
    saved = native_res["per_run"][R.RELEASE_RUN]["tuned"]["overall"]
    METRIC_TR = {"example_f1": "Örnek F1", "example_auroc": "Örnek AUROC", "span_f1": "Span F1"}
    display(pd.DataFrame({"canlı": {METRIC_TR[m]: live[m] for m in METRIC_TR},
                          "kayıtlı (notebook 10)": {METRIC_TR[m]: saved[m] for m in METRIC_TR}}).round(3))
    print(f"cevap başına {timing['sec_per_example'] * 1000:.0f} ms")

# %% [markdown]
# ## 5 · Tam mod: nihai modeli yeniden eğitme ve değerlendirme
# Sadece `MODE = "full"` olduğunda çalışır (L4 veya A100, ~2 saat). RAGTruth-TR'yi ve kaynak kimliklerini bulmak için
# İngilizce RAGTruth'u indirir, R2'yi `configs/r2.yaml` ayarlarıyla seed 42 kullanarak eğitir, eşiklerini geliştirme
# kümesinde seçer ve nihai testi bir kez puanlar; klasik yöntemler notebook 02'deki gibi yeniden kurulur. GPU eğitimi
# bit düzeyinde aynı sonucu vermediği için yeni sayılar kayıtlı çalıştırmayla karşılaştırılır, birebir eşitlik beklenmez.

# %%
if MODE == "full":
    import dataclasses, torch
    from hdtr import data as D
    from hdtr.baselines import LexicalOverlap, WordLogReg
    from hdtr.evaluation import score, tune_thresholds
    from hdtr.infer import predict_many
    from hdtr.train import RunConfig, train

    # Veri: RAGTruth-TR (Hugging Face) + kaynak kimliği için İngilizce aslıyla hizalama
    tr = D.load_ragtruth_tr()
    signals = D.align_by_order(tr, D.load_ragtruth_en(cache_dir=f"{OUT_DIR}/cache"))
    assert signals["pass"].mean() > 0.99
    tr["source_id"] = signals["source_id"].values
    dev, test = tr.loc[splits["dev"]], tr.loc[splits["test"]]

    # Eğitim: R2 tarifi (AdamW, lr 3e-5, ağırlıklı cross-entropy, early stopping)
    cfg = RunConfig.from_yaml(f"{REPO_DIR}/configs/r2.yaml")
    cfg = dataclasses.replace(cfg, name="r2_mmbert_s42_rerun", seed=42)
    run = train(cfg, tr.loc[splits["train_clean"]], tr.loc[splits["validation_clean"]], f"{OUT_DIR}/r2_rerun")
    model_full, tok_full = run["model"].eval(), run["tokenizer"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dev_probs, _ = predict_many(model_full, tok_full, zip(dev["prompt"], dev["answer"]), max_length=cfg.max_length)
        test_probs, _ = predict_many(model_full, tok_full, zip(test["prompt"], test["answer"]), max_length=cfg.max_length)
    th = tune_thresholds(dev, dev_probs)        # eşikler sadece geliştirme kümesinde seçilir
    new = {"example_f1": score(test, test_probs, th["tau_example"])["overall"]["example_f1"],
           "span_f1": score(test, test_probs, th["tau_span"])["overall"]["span_f1"]}
    old = final_res["per_run"]["r2_mmbert_s42"]["full"]["tuned"]["overall"]
    display(pd.DataFrame({"yeniden eğitilen": new, "kayıtlı r2_mmbert_s42": {m: old[m] for m in new}}).round(3))
    print("geliştirme kümesi eşikleri:", {k: float(th[k]) for k in ("tau_example", "tau_span")})

    # Klasik yöntemler: TF-IDF sözcük örtüşmesi ve kelime özellikli lojistik regresyon
    train_clean = tr.loc[splits["train_clean"]]
    lex = LexicalOverlap().fit(train_clean["prompt"].sample(3000, random_state=0), train_clean["answer"].sample(3000, random_state=0))
    fit = train_clean.sample(4000, random_state=0)
    logreg = WordLogReg(lex).fit(fit["prompt"], fit["answer"], fit["labels"])
    rows = {}
    for name, m in {"classical_lexical_overlap": lex, "classical_word_logreg": logreg}.items():
        s = systems[name]
        p = [m.predict_char_probs(a, b) for a, b in zip(test["prompt"], test["answer"])]
        rows[F.name(name)] = {"örnek F1": score(test, p, s["tau_example"])["overall"]["example_f1"],
                              "kayıtlı": final_res["per_run"][name]["full"]["tuned"]["overall"]["example_f1"]}
    display(pd.DataFrame(rows).T.round(3))
else:
    print("MODE = 'quick': eğitim atlandı.")

# %% [markdown]
# ## Özet
# - Aynı değerlendirme kuralları altında nihai model (temizlenmiş RAGTruth-TR ile fine-tune edilmiş çok dilli mmBERT-base),
#   geliştirme kümesinde seçilen en iyi mevcut Türkçe dedektörü **örnek F1'de +0,070**, **span F1'de +0,100** farkla geçti
#   (%95 güven aralıkları sıfırın üstünde); keşifsel karşılaştırmalarda da bütün mevcut dedektörlerden iyi.
# - Kazancın büyük kısmı temel model seçiminden geliyor. Eşikler ve değerlendirme kuralları sonuçları çok değiştirdiği
#   için bütün kararlar test açılmadan önce donduruldu.
# - Doğal Türkçe cevaplarda bütün dedektörler ciddi şekilde düşüyor; özgün Türkçe veriyle eğitim en çok yardım eden adım.
#
# Rapor, sunum, kod ve veri: GitHub deposu.
