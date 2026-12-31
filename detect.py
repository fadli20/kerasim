import json, os
from ultralytics import YOLO
import paho.mqtt.client as mqtt

IMG = "images/capture.jpg"
MODEL = "best.pt"   # letak dalam repo

model = YOLO(MODEL)
results = model(IMG, conf=0.4, imgsz=320)

detected = False
for r in results:
    for box in r.boxes:
        label = model.names[int(box.cls[0])]
        if label.lower() in ("monkey", "monyet", "beruk"):
            detected = True
            break

payload = json.dumps({"monkey": detected})

# Publish MQTT
c = mqtt.Client()
c.connect(os.environ["MQTT_HOST"], int(os.environ["MQTT_PORT"]), 60)
c.publish(os.environ["MQTT_TOPIC"], payload, qos=1)
c.disconnect()

# Simpan keputusan untuk dashboard
with open("result.json", "w") as f:
    f.write(payload)
print("Keputusan:", payload)
