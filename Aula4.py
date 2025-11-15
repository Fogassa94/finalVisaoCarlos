import cv2

drawing = False
ix, iy = 0, 0
fx, fy = 0, 0
roi_selected = False

def draw_rectangle(event, x, y, flags, param):
    global ix, iy, fx, fy, drawing, roi_selected

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            fx, fy = x, y

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        fx, fy = x, y
        roi_selected = True

video = cv2.VideoCapture("C:/contagem git/escalator.mp4")

ret, frame = video.read()
frame = cv2.resize(frame, (1280, 720))

cv2.namedWindow("Selecione a área de interesse")
cv2.setMouseCallback("Selecione a área de interesse", draw_rectangle)

while True:
    temp = frame.copy()

    if drawing or roi_selected:
        cv2.rectangle(temp, (ix, iy), (fx, fy), (0, 255, 100), 3)

    cv2.imshow("Selecione a área de interesse", temp)

    key = cv2.waitKey(1) & 0xFF
    if key == 13 and roi_selected:
        break
    elif key == 27:
        video.release()
        cv2.destroyAllWindows()
        exit()

x, y = min(ix, fx), min(iy, fy)
w, h = abs(fx - ix), abs(fy - iy)

print(f"\n Área selecionada:")
print(f"x={x}, y={y}, w={w}, h={h}")
print(f"Porcentagem da imagem: {round((w*h)/(1280*720)*100, 2)}%")

roi = frame[y:y+h, x:x+w]
cv2.imshow("Região selecionada (ROI)", roi)

cv2.waitKey(0)
cv2.destroyAllWindows()
video.release()
