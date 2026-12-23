# stream-roi-counter
Real-time RTSP/video object detection and ROI line-crossing counter with FPS/latency metrics and Docker.
## Metrikler ve Gözlemler
- **Video Okuma Hızı (I/O):** `annotated.mp4` için 395 kare, 1.26 sn, **314.59 FPS** (~3.2 ms/kare) — *Not: Bu ölçüm yalnızca OpenCV okuma hızıdır; model çıkarım (inference) süresi ayrıca ölçülmemiştir.*
- **Hata / Yanlış Pozitif Notu:** Kalabalık ve yan yana geçişlerde (occlusion) kareler arası kutu/tespit düşüşü ve ID sürekliliğinde kopma gözlemlendi.
- **Görsel Kanıt:** `demo_1.png`, `demo_2.png`
