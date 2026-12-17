"""
PROJE ADI: Baykar AI - Otonom İHA Nesne Tespit Sistemi
GELİŞTİRİCİ: Reyhan Gökmen
TEKNOLOJİ: YOLOv8 (Deep Learning) & CustomTkinter (GUI)
AÇIKLAMA: Bu yazılım, transfer learning ile eğitilmiş YOLOv8 modelini kullanarak 
          operasyonel kayıt (loglama) yeteneğine sahip bir İHA tespit paneli sunar.
"""
import customtkinter as ctk
from ultralytics import YOLO
import threading
import os
import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- MODÜLER YARDIMCI FONKSİYONLAR ---
def log_system_event(event_name, details=""):
    """Sistem olaylarını zaman damgasıyla yerel dosyaya kaydeder (İzlenebilirlik için)."""
    log_path = "baykar_sistem_loglari.txt"
    zaman = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{zaman}] OLAY: {event_name} | DETAY: {details}\n")

# Görünüm Ayarları
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class BaykarPanel(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Baykar AI - Drone Analiz Sistemi")
        self.geometry("500x450")

        # Model Yolu (Özel eğitilmiş ağırlıklar)
        # NOT: 10 Epoch eğitim, transfer learning optimizasyonu için seçilmiştir.
        model_yolu = os.path.join(BASE_DIR, "models", "best.pt")
        
        try:
            self.model = YOLO(model_yolu)
            self.status_text = "Sistem Hazır: Model Yüklendi"
            self.status_color = "green"
            log_system_event("MODEL_YUKLEME", "Model basariyla entegre edildi.")
        except Exception as e:
            self.status_text = "Hata: Model Dosyası Bulunamadı!"
            self.status_color = "red"
            log_system_event("MODEL_HATASI", str(e))

        # --- ARAYÜZ BİLEŞENLERİ ---
        self.label_title = ctk.CTkLabel(self, text="İHA NESNE TESPİT PANELİ", font=("Arial", 22, "bold"))
        self.label_title.pack(pady=20)

        self.btn_cam = ctk.CTkButton(self, text="CANLI KAMERAYI BAŞLAT", command=self.run_camera, height=45)
        self.btn_cam.pack(pady=10, padx=30, fill="x")

        self.btn_video = ctk.CTkButton(self, text="DRONE VİDEO ANALİZİ", command=self.run_video, height=45)
        self.btn_video.pack(pady=10, padx=30, fill="x")

        self.status_label = ctk.CTkLabel(self, text=self.status_text, text_color=self.status_color, font=("Arial", 14, "bold"))
        self.status_label.pack(pady=20)

    def run_camera(self):
        log_system_event("KAMERA_BASLATILDI", "Canli yayin tespiti aktif.")
        threading.Thread(target=lambda: self.model.predict(source=0, show=True, conf=0.2)).start()
        self.status_label.configure(text="Durum: Kamera Aktif", text_color="orange")

    def run_video(self):
        video_path = os.path.join(BASE_DIR, "test.mp4")
        
        if not os.path.exists(video_path):
            self.status_label.configure(text="Hata: Video bulunamadı!", text_color="red")
            log_system_event("DOSYA_HATASI", "test.mp4 bulunamadi.")
            return

        def start_inference():
            # NOT: conf=0.10 degeri, kucuk nesne tespiti (High Recall) icin bilincli secilmistir.
            log_system_event("ANALIZ_BASLADI", f"Dosya: {video_path}")
            
            self.model.predict(
                source=video_path, 
                show=True, 
                conf=0.10, 
                save=True,
                line_width=2
            )
            
            log_system_event("ANALIZ_TAMAMLANDI", "Sonuclar 'runs' klasörüne kaydedildi.")
            self.status_label.configure(text="Durum: Analiz Klasöre Kaydedildi", text_color="green")

        threading.Thread(target=start_inference).start()
        self.status_label.configure(text="Durum: Hassas Analiz Yapılıyor...", text_color="cyan")

if __name__ == "__main__":
    app = BaykarPanel()
    app.mainloop()
