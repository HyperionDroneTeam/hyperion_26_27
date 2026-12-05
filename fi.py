import os
import requests
import cv2
from ultralytics import YOLO
import torch

# ------------------------- ΡΥΘΜΙΣΕΙΣ -------------------------
MODEL_URL = "https://github.com/kamil-bednarek/yolo-trained-models/raw/main/v11/deteksi-asap-api-fire-and-smoke/weights/best.pt"
MODEL_PATH = "fire_smoke.pt"
CONFIDENCE_THRESHOLD = 0.5       # Όριο εμπιστοσύνης (0-1)
IOU_THRESHOLD = 0.45             # Όριο για μη-μέγιστη καταστολή
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# -------------------------------------------------------------

def download_model():
    """Κατεβάζει το μοντέλο από το GitHub αν δεν υπάρχει ήδη."""
    if os.path.exists(MODEL_PATH):
        print(f"✓ Το μοντέλο {MODEL_PATH} υπάρχει ήδη.")
        return
    print("⏳ Γίνεται λήψη του μοντέλου από το GitHub...")
    try:
        response = requests.get(MODEL_URL, stream=True)
        response.raise_for_status()
        with open(MODEL_PATH, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"✓ Το μοντέλο αποθηκεύτηκε ως {MODEL_PATH}")
    except Exception as e:
        print(f"✗ Σφάλμα λήψης: {e}")
        exit(1)

def detect_from_image(model, image_path):
    """Ανίχνευση από αρχείο εικόνας"""
    results = model(image_path, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD)
    for r in results:
        im_array = r.plot()
        cv2.imshow("Fire Detection", im_array)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def detect_from_webcam(model):
    """Ανίχνευση σε πραγματικό χρόνο από webcam"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Δεν μπόρεσε να ανοίξει η κάμερα")
        return
    print("Πατήστε 'q' για έξοδο.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD)
        for r in results:
            frame = r.plot()
        cv2.imshow("Fire Detection - Live", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def detect_from_video(model, video_path):
    """Ανίχνευση από αρχείο βίντεο"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Δεν μπόρεσε να ανοίξει το βίντεο")
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD)
        for r in results:
            frame = r.plot()
        cv2.imshow("Fire Detection - Video", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("🔥 Fire Detection με YOLOv11 (αυτόματο κατέβασμα μοντέλου)")
    print(f"Χρήση συσκευής: {DEVICE.upper()}")

    # 1. Κατέβασμα μοντέλου
    download_model()

    # 2. Φόρτωμα μοντέλου
    try:
        model = YOLO(MODEL_PATH).to(DEVICE)
        print("✓ Μοντέλο φορτώθηκε επιτυχώς")
    except Exception as e:
        print(f"✗ Σφάλμα φορτώματος μοντέλου: {e}")
        exit(1)

    # 3. Επιλογή τρόπου λειτουργίας
    print("\nΕπιλέξτε τρόπο λειτουργίας:")
    print("1 - Ανίχνευση από εικόνα")
    print("2 - Ανίχνευση από webcam")
    print("3 - Ανίχνευση από αρχείο βίντεο")
    choice = input("Δώστε επιλογή (1/2/3): ").strip()

    if choice == "1":
        img_path = input("Δώστε path της εικόνας: ").strip()
        detect_from_image(model, img_path)
    elif choice == "2":
        detect_from_webcam(model)
    elif choice == "3":
        video_path = input("Δώστε path του βίντεο: ").strip()
        detect_from_video(model, video_path)
    else:
        print("Μη έγκυρη επιλογή")
