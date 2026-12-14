# Yayın rehberi — Türkçe

## Paketin amacı

Bu paket gerçek benchmark kayıtlarından hazırlanmış açık teknik araştırma yayın adayını içerir. Ana rapor ve uluslararası platform metinleri İngilizcedir. LinkedIn ve Türkçe topluluk için ayrıca Türkçe metinler vardır. Henüz internete yüklenmedi.

## Önerilen sıra

1. `RELEASE_CHECKLIST.md` içindeki kontrolleri tamamla. Hugging Face revision'ını orijinal Colab logundan doğrula; isim, lisans ve kaynak kodu yayın izinlerini netleştir. `CITATION.template.cff` içindeki yer tutucuları düzelt. Orijinal `.ipynb` dosyaları eklenmeden birebir inference tekrarlanabilirliği iddiası yapma.
2. GitHub'da `qwen4-inference-benchmarks` gibi bir repo oluştur. README, teknik rapor, data, figures, scripts ve yöntem dokümanlarını yükle. Generated code JSONL dosyalarını yayınlamadan önce lisans/secret kontrolü yap; gerekirse çıkar. Repo bağlantısı oluşunca bütün `[REPO_URL]` yer tutucularını değiştir.
3. `posts/huggingface_discussion.md`: model topluluğu. `05_context_fit_matrix.png` ve `06_iq3_context_memory.png` ile paylaş.
4. `posts/reddit_localllama.md`: teknik topluluk. Kodlama grafiği, context matrisi ve MTP gecikme grafiğini ekle.
5. `posts/linkedin_tr.md` veya `linkedin_en.md`: profesyonel paylaşım. `10_social_summary.png` kullan.
6. `posts/x_thread_en.md`: 7 parçalı thread; uygun görselleri ilgili parçalara ekle.
7. `posts/technical_blog_en.md`: blog / teknik yazı; görselleri platforma yükleyip göreli yolları düzenle.

## Kullanılacak doğru ifadeler

- "256K allocated context; 246,524 actual retrieval input tokens." 256K genel reasoning iddiası değil.
- "84/100 vs 86/100 selected EvalPlus Plus tasks." Tam veri seti skoru değil.
- "No statistically significant difference detected, p=0.625." Eşdeğerlik kanıtı değil.
- "108/108 numeric answers across three repeated task types." 108 bağımsız soru veya genel %100 reasoning değil.
- "72.47 vs 72.17 selected median decode tokens/s." End-to-end hız değil; MTP draft sayıları farklı.
- "2.73 CU/h reported session rate; estimated cost." Hesap faturası değil.

Ana teknik rapor: `report/technical_report.pdf`. Tüm tablolar ve yöntem: Markdown sürüm. PNG'ler sosyal medya, SVG'ler vektör düzenleme ve teknik belge için uygundur. Grafikler, analiz scriptiyle ham CSV'lerden yeniden üretilebilir.
