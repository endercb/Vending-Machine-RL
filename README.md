# Otomat Makinesi Ürün Yenileme Kararı

![Otomat Simülasyonu](otomat_simulasyon.gif)

Bu proje, bir otomat makinesinin içindeki ürünlerin tükenme hızına göre lojistik ekibinin otomata en optimum ne zaman uğraması gerektiğine karar veren bir Pekiştirmeli Öğrenme ajanı içermektedir.

Ajan, klasik Tabular Q-Learning algoritması kullanılarak hiçbir kural yazılmadan sadece ödül ve ceza mekanizması ile sıfırdan eğitilmiştir.

## 🎯 Problem Tanımı ve RL Mantığı

Otomatın rafı çok sık yenilenirse yüksek lojistik maliyeti oluşur. Geç yenilenirse ürünler tamamen biter, gelen müşteri talebi karşılanamaz ve boş raf cezası yenir. Simülasyonda her ürün için her gün 0-2 adet arasında rastgele talep oluşmaktadır.

Ajanımız, hangi rafta kaç ürün kaldığını izleyerek karı maksimize edecek en doğru zamanı keşfetmeyi öğrenmiştir. Modeli eğitirken Durum Uzayını daraltmak için ürünleri sıralayarak simetriden faydalanılmış ve öğrenme süreci optimize edilmiştir.

### Reinforcement Learning Bileşenleri

*   **State:** 5 farklı ürünün stok seviyeleri. Her ürün maksimum 10 kapasitelidir.
*   **Action:**
    *   `0`: Bekle
    *   `1`: Lojistik Çağır. Tüm stoklar anında 10 seviyesine dolar.
*   **Reward:** 
    *   `+10` Satılan Ürün Karı: Satılan her ürün için verilir.
    *   `-100` Lojistik Maliyeti: Lojistik çağırıldığında tek seferlik kesilir.
    *   `-10` Boş Raf Cezası: Stok 0 iken müşteri gelirse kaçırılan her satış için kesilir.

## 📁 Proje Dosyaları

*   `env.py`: 5 ürünlü ve rastgele talep üreten ortam dosyası.
*   `train.py`: Ajanı Q-Learning algoritması ile eğiten kod.
*   `evaluate.py`: Eğitilmiş modeli test ortamında çalıştıran kod.
*   `visualize.py`: Eğitilmiş modeli Matplotlib ile okuyarak animasyon oluşturan kod.

## 🚀 Çalıştırma

Gerekli paketleri kurun:
```bash
pip install numpy matplotlib pillow
```

Modeli sıfırdan eğitmek için:
```bash
python train.py
```

Eğitilmiş modelin stok kararlarını izlemek için:
```bash
python evaluate.py
```

Simülasyon animasyonunu yeniden oluşturmak için:
```bash
python visualize.py
```
