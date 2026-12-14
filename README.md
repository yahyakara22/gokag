# GOKAG: Afet sonrası geçici şebeke için İHA filosu görev planlayıcısı (MVP)

Sabit kanatlı, yazılım tabanlı LTE baz istasyonu taşıyan İHA'lardan oluşan bir filonun
afet bölgesinde nereye, kaç uçakla ve hangi düzende konuşlanacağını hesaplar.

## Modüller
| Modül | Görev |
|---|---|
| `gokag/aero.py` | İHA havada kalma süresi, seyir hızı, güç (sürükleme kutupsalı + batarya) |
| `gokag/coverage.py` | Hava-yer yol kaybı (Al-Hourani vd., 2014), link bütçesi, kapsama yarıçapı |
| `gokag/scenario.py` | Nüfus ızgarası, baz istasyonları, deprem kaynaklı arızalar (şimdilik sentetik) |
| `gokag/planner.py` | Kapasite sınırlı, girişim mesafeli açgözlü (greedy) yörünge yerleşimi |
| `gokag/fleet.py` | Kesintisiz hizmet için yörünge başına uçak sayısı, backhaul atlama sayısı |
| `gokag/real.py` | 6 Şubat 2023 bölgesi: WorldPop nüfus, OpenCelliD/tahmini istasyon, fay izine göre arıza (1600/3400 orana kalibre) |
| `gokag/gridplan.py` | Büyük ızgarada FFT tabanlı hızlı yerleşim |
| `run_real.py` | Gerçek nüfusla deprem senaryosu → `out_real/` |
| `run_hatay.py` | Hatay pilot senaryosu, filo büyüklüğü taraması → `out_hatay/` |
| `run_demo.py` | Uçtan uca demo → `out/plan.json`, `out/harita.png`, `out/filo_egrisi.png` |

## Çalıştırma
```
python -m venv .venv && .venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python run_demo.py                 # sentetik senaryo
.venv\Scripts\python run_hatay.py --uav 10       # Hatay pilotu (veri: data/README.md)
.venv\Scripts\python run_real.py --uav 25        # 11 il, 6 Şubat 2023 bölgesi
```

## Bilinen sınırlamalar / sonraki adımlar
- OpenCelliD dosyası `data/raw/opencellid/` klasörüne konursa otomatik kullanılır; yoksa istasyonlar nüfusa göre tahmin edilir.
- Fay izleri elle sayısallaştırılmış yaklaşık izlerdir; arıza modeli mesafeye bağlı basit üstel modeldir.
- AFAD toplanma alanları henüz eklenmedi.

## Veri kaynakları ve lisanslar
- WorldPop (2020) Türkiye 1 km nüfus, CC BY 4.0, www.worldpop.org
- OpenCelliD (kullanılırsa), CC BY-SA 4.0
- Arazi (DEM) gölgelemesi yok; düz arazi varsayımı.
- Ayakta kalan istasyonların trafik sıkışması modellenmiyor.
- İHA başına kullanıcı kapasitesi (150) seçilecek eNodeB'nin gerçek değeriyle güncellenmeli.
- Greedy yerleşim yerine tam sayılı programlama / metasezgisel karşılaştırması eklenebilir.
