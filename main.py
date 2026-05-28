import cv2
import mediapipe as mp
import time
import pygame

# OPTIMASI ULTRA: Set buffer sekecil mungkin (256) untuk respon audio instan tanpa jeda milidetik
pygame.mixer.pre_init(44100, -16, 2, 256)
pygame.mixer.init()

# Setup MediaPipe Hands
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_draw

# Diturunkan sedikit confidence-nya agar deteksi pergantian bentuk jari jauh lebih agresif dan cepat
detektor = mp_hands.Hands(min_detection_confidence=0.55, min_tracking_confidence=0.5)
cap = cv2.VideoCapture(0)

# Variabel untuk mengunci isyarat yang sedang aktif
isyarat_aktif = ""

print("Membuka Kamera... Tekan 'q' untuk berhenti.")

while cap.isOpened():
    success, img = cap.read()
    if not success: 
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = detektor.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            lm = hand_landmarks.landmark
            jari = []
            
            # 1. Logika Jempol
            if lm[4].x > lm[3].x:
                jari.append(1)
            else:
                jari.append(0)
                
            # 2. Logika 4 Jari Lainnya
            tips_id = [8, 12, 16, 20]
            pips_id = [6, 10, 14, 18]
            
            for i in range(4):
                if lm[tips_id[i]].y < lm[pips_id[i]].y:
                    jari.append(1)
                else:
                    jari.append(0)

            # --- PENENTUAN ISYARAT ---
            isyarat_sekarang = "netral"
            suara_target = None
            
            if jari == [1, 1, 1, 1, 1]:
                isyarat_sekarang = "info"
                suara_target = "info.mp3"
            elif jari == [1, 0, 0, 0, 0]:
                isyarat_sekarang = "bro"
                suara_target = "bro.mp3"
            elif jari == [1, 1, 0, 0, 1]:
                isyarat_sekarang = "jokowi"
                suara_target = "jokowi.mp3"

            # --- LOGIKA PERGANTIAN INSTAN ---
            # Jika isyarat tangan berubah dari sebelumnya, langsung ganti suaranya!
            if isyarat_sekarang != isyarat_aktif:
                isyarat_aktif = isyarat_sekarang  # Update isyarat aktif saat ini
                
                if suara_target:
                    try:
                        pygame.mixer.music.stop()  # POTONG/MATIKAN suara lama seketika
                        pygame.mixer.music.load(suara_target)
                        pygame.mixer.music.play()  # MAINKAN suara baru langsung
                    except Exception as e:
                        print(f"Error audio: {e}")
                else:
                    # Jika tangan kembali ke posisi acak/netral, matikan suara yang sedang jalan
                    pygame.mixer.music.stop()

    cv2.imshow("Hasil Deteksi AI", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()