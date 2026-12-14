# Türkçe teknik topluluk paylaşımı

**Başlık:** Tek NVIDIA L4 üzerinde Qwen4 35B-A3B: 256K context, quantization ve MTP karşılaştırması

Colab L4 üzerinde dört GGUF profiliyle yaptığım deneylerde, hızın yanında VRAM, kod doğruluğu ve uzun context performansını ölçtüm. İki finalist IQ3_XXS ve IQ4_XS, 100 eşleştirilmiş EvalPlus görevinin genişletilmiş testlerinde 84 ve 86 doğru çözüm üretti. Fark istatistiksel olarak anlamlı bulunmadı (p=0,625); eşdeğerlik sonucuna varmak için yeterli değil.

IQ3 yaklaşık 3 GiB daha fazla boş VRAM sağladı; seçilen medyan hızlar 72,47 ve 72,17 token/s. 40 context konfigürasyonundan 27'si tamamlandı. IQ3 ile 256K context ayrıldı, en uzun gerçek retrieval girdisi 246.524 token oldu. 81/81 işaret bulunurken ilk katı reasoning testi hiçbir konfigürasyonda geçilmedi. Bu önemli bir ayrım: modelin bir bilgiyi bulması, doğru kullanması anlamına gelmiyor.

Takip deneyinde 108/108 sayısal doğru yanıt aldım ancak bunlar üç görevin farklı koşullarda tekrarı. MTP kısa girdilerde gecikmeyi azalttı; uzun girdilerde prefill baskın hale geldi.

Tek GPU üzerinde keşifsel bir çalışma; tam EvalPlus skoru, genel reasoning başarısı veya üretim güvenilirliği iddiası değil. Rapor, veri tabloları ve grafikler: https://github.com/tuncaycelikkanat/qwen4-inference-benchmarks

Farklı GPU'larda aynı koşulları tekrarlayanların sonuçlarını karşılaştırmak isterim.
