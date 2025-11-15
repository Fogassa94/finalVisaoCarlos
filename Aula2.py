import cv2
import numpy as np

video = cv2.VideoCapture("C:/contagem git/escalator.mp4")

fgbg = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=20, detectShadows=True)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 800))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (9, 9), 0)

    mask = fgbg.apply(gray)

    mask[mask == 127] = 0

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=3)
    mask = cv2.dilate(mask, kernel, iterations=4)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 900 < area < 7000:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.putText(frame, f"Area:{int(area)}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 3)

    combined = cv2.hconcat([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
    cv2.imshow("Detecção Aprimorada (Esquerda = Original / Direita = Máscara)", combined)

    if cv2.waitKey(20) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()
