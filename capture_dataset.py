import cv2
import os
from HandTrackingModule import HandDetector

# Change label here: "start" or "stop"
LABEL = "stop"   # 🔁 change to "stop" later

SAVE_PATH = f"dataset/{LABEL}"
os.makedirs(SAVE_PATH, exist_ok=True)

cap = cv2.VideoCapture(0)
detector = HandDetector(detectionCon=0.8)

count = 0

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    frame = detector.findHands(frame)
    lmList = detector.findPosition(frame)

    cv2.putText(frame, f"Label: {LABEL}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f"Images: {count}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.putText(frame, "Press 'S' to Save | 'Q' to Quit",
                (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 255), 2)

    cv2.imshow("Dataset Capture", frame)

    key = cv2.waitKey(1)

    if key == ord('s') and lmList:
        img_path = f"{SAVE_PATH}/{count}.jpg"
        cv2.imwrite(img_path, frame)
        count += 1
        print("Saved:", img_path)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()