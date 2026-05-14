import cv2
import numpy as np
import time
from HandTrackingModule import HandDetector

# Camera
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

detector = HandDetector(detectionCon=0.8)

# Canvas
canvas = np.zeros((480, 640, 3), np.uint8)
xp, yp = 0, 0

brush_thickness = 8
eraser_thickness = 40

draw_color = (255, 0, 255)
color_name = "PINK"

# Color palette
palette_height = 70
colors = [
    (0, 100, (255, 0, 255), "PINK"),
    (100, 200, (255, 0, 0), "BLUE"),
    (200, 300, (0, 255, 0), "GREEN"),
    (300, 400, (0, 0, 255), "RED"),
    (400, 500, (0, 255, 255), "YELLOW"),
    (500, 570, (0, 0, 0), "BLACK"),
    (570, 640, (255, 255, 255), "WHITE"),
]

last_color_time = 0
color_delay = 0.6  # seconds

def fingersUp(lmList):
    fingers = []
    fingers.append(1 if lmList[4][1] > lmList[3][1] else 0)
    for tip in [8, 12, 16, 20]:
        fingers.append(1 if lmList[tip][2] < lmList[tip - 2][2] else 0)
    return fingers

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame = detector.findHands(frame)
    lmList = detector.findPosition(frame)

    # Draw color palette
    for c in colors:
        cv2.rectangle(frame, (c[0], 0), (c[1], palette_height), c[2], -1)

    if lmList:
        fingers = fingersUp(lmList)
        x1, y1 = lmList[8][1], lmList[8][2]

        # 🟢 Fingertip cursor dot
        cv2.circle(frame, (x1, y1), 8, (255, 255, 255), -1)

        # 🎨 COLOR SELECTION (with delay)
        if y1 < palette_height:
            current_time = time.time()
            if current_time - last_color_time > color_delay:
                for c in colors:
                    if c[0] < x1 < c[1]:
                        draw_color = c[2]
                        color_name = c[3]
                        last_color_time = current_time
                xp, yp = 0, 0

        # ✍️ DRAW MODE
        elif fingers[1] == 1 and fingers != [0, 0, 0, 0, 0]:
            cv2.putText(frame, "DRAW MODE", (10, 460),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, draw_color, 2)

            if xp == 0 and yp == 0:
                xp, yp = x1, y1

            cv2.line(canvas, (xp, yp), (x1, y1), draw_color, brush_thickness)
            xp, yp = x1, y1

        # 🧽 ERASE MODE
        elif fingers == [0, 0, 0, 0, 0]:
            cv2.putText(frame, "ERASE MODE", (10, 460),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.circle(canvas, (x1, y1), eraser_thickness, (0, 0, 0), -1)
            xp, yp = 0, 0

        else:
            xp, yp = 0, 0

    # Show selected color
    cv2.putText(frame, f"COLOR: {color_name}", (450, 460),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, draw_color, 2)

    # Merge canvas
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)

    cv2.imshow("AI Virtual Whiteboard", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()