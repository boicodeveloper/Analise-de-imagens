from ultralytics import YOLO
import cv2    

model = YOLO("yolov8n.pt")

results = model.predict(source="aeroporto.jpeg",show=True)

for r in results:
    img_com_caixas = r.plot()

    cv2.imshow("Resultado YOLO", img_com_caixas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()