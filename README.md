# Drone Nesne Tespiti (YOLOv8)

YOLOv8 ile kamera veya video üzerinde nesne tespiti yapan, CustomTkinter arayüzlü bir deneme projesi.

## Özellikler
- Canlı kameradan nesne tespiti
- Video dosyasında nesne tespiti ve sonucun kaydedilmesi
- İşlem adımlarının zaman damgalı loglanması

## Kurulum
```
pip install -r requirements.txt
python app.py
```
Video analizi için kendi videonuzu `test.mp4` adıyla proje klasörüne koyun.

## Model
`yolov8n` üzerinden, Ultralytics'in 8 görsellik örnek veri seti `coco8` ile 10 epoch eğitilmiştir.
Bu veri seti yalnızca deneme amaçlıdır; `results/` altındaki metrikler gerçek drone görüntülerindeki
başarıyı göstermez.

## Not
Kişisel bir öğrenme projesidir; Baykar veya başka bir şirketle bağlantısı yoktur.
