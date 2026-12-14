# LinkedIn — Türkçe

Tek bir NVIDIA L4 (nominal 24 GB) üzerinde büyük dil modeli çıkarım performansını inceleyen deneysel bir çalışma tamamladım. Amacım yalnızca token/s hızını ölçmek değil; doğruluk, VRAM, context kapasitesi ve maliyet arasındaki ödünleşimleri görmekti.

Qwen4-35B-A3B GGUF ve llama.cpp CUDA ile dört quantization profili, 200 kod çözümü, 40 context/KV cache konfigürasyonu ve 108 takip reasoning isteğini değerlendirdim.

Öne çıkan sonuçlar:
• IQ3 ve IQ4, 100 eşleştirilmiş EvalPlus sorusunun genişletilmiş testlerinde %84 ve %86 başarı gösterdi (McNemar p=0,625; eşdeğerlik kanıtı değil).
• IQ3, seçilen profillerde yaklaşık 3 GiB daha fazla boş VRAM sağladı; iki modelin medyan decode hızı yaklaşık 72 token/s idi.
• IQ3 ile 262.144 token context ayrıldı; test edilen en uzun retrieval girdisi 246.524 token. Tamamlanan 27 konfigürasyonda 81/81 işaret bulundu.
• Retrieval başarısı reasoning başarısını garanti etmiyor. İlk katı reasoning kontrolünde 27 konfigürasyonun hiçbiri geçemedi. Takip deneyinde doğru sayısal yanıtlar elde edildi, fakat yalnızca üç farklı görev tekrarlandı.

Ham sonuçlardan türetilen tabloları, yöntem raporunu, grafik üretim kodunu ve sınırlamaları içeren teknik paketi hazırladım. Bu çalışma tek donanım üzerinde keşifsel bir benchmark; tam veri seti veya genel model doğruluğu iddiası taşımıyor.

Rapor ve veri: https://github.com/tuncaycelikkanat/qwen4-inference-benchmarks

#YapayZeka #MakineÖğrenmesi #LLM #Benchmark #AçıkKaynak

Görsel: `10_social_summary.png`.
