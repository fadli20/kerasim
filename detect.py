import json
import os
import paho.mqtt.client as mqtt
from ultralytics import YOLO

IMG = "images/capture.jpg"
MODEL = "best.pt"

print("Loading model:", MODEL, flush=True)
model = YOLO(MODEL)

print("Running inference on:", IMG, flush=True)
results = model(IMG, conf=0.4, imgsz=320)

detected = False
for r in results:
    for box in r.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        conf = float(box.conf[0])
        print(f"Detected: {label} ({conf:.2f})", flush=True)
        if label.lower() in ("monkey", "monyet", "beruk"):
            detected = True

payload = json.dumps({"monkey": detected})
print("Keputusan:", payload, flush=True)

host = os.environ["MQTT_HOST"]
port = int(os.environ["MQTT_PORT"])
topic = os.environ["MQTT_TOPIC"]

# Serasi paho-mqtt 1.x dan 2.x
try:
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
except AttributeError:
    c = mqtt.Client()

print(f"Connecting MQTT {host}:{port} ...", flush=True)
c.connect(host, port, 60)

info = c.publish(topic, payload, qos=1)
info.wait_for_publish(timeout=10)  # penting supaya mesej betul-betul dihantar
print("MQTT published OK", flush=True)

c.disconnect()

with open("result.json", "w") as f:
    f.write(payload)
