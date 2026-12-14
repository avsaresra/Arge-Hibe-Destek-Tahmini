# Ar-Ge Proje Hibe Kabul Durumu Tahmin Uygulaması

Bu depo, **Ar-Ge Proje Hibe Destek Kabul Durumu Veri Seti** (3.000 satır, 11 öznitelik, `%15` kabul / `%85` red sınıf dağılımı) üzerinde yapılan boyut indirgeme (PCA, LDA, ICA) ve sınıflandırma karşılaştırmaları sonucunda en iyi sonucu veren modelin **Streamlit** arayüzüne aktarılmış halini içerir.

## En Başarılı Model ve Sonuçlar
Farklı boyut indirgeme yöntemleri ve sınıflandırıcılar karşılaştırıldığında en yüksek performansı **LDA (1 bileşen) + Gaussian Naive Bayes** ikilisi vermiştir:

* **Boyut İndirgeme:** LDA (`n_components=1` — 11 öznitelikten 1 bileşene)
* **Model:** Gaussian Naive Bayes
* **Accuracy:** `0.9133`
* **F1-Score:** `0.6790`
* **ROC-AUC:** `0.9334`
* **Precision:** `0.7639`
* **Sensitivity (Recall):** `0.6111`
* **Specificity:** `0.9667`

## Depodaki Dosyalar
* `app.py` — Streamlit web arayüzü ve tahmin kodu
* `requirements.txt` — Gerekli Python paketleri
* `scaler.joblib` — Eğitim seti üzerinde fit edilmiş `StandardScaler`
* `lda_1comp.joblib` — Eğitim seti üzerinde fit edilmiş 1 bileşenli `LDA` dönüştürücüsü
* `nb_lda_model.joblib` — Eğitilmiş `GaussianNB` modeli
* `feature_columns.joblib` — Öznitelik sıralaması
* `grant_predictions_extended.csv` — Veri seti

## Çalıştırma
Yerelde çalıştırmak için:

```bash
pip install -r requirements.txt
streamlit run app.py
