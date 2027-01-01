import json
import os
import time
import paho.mqtt.client as mqtt
from ultralytics import YOLO

IMG = "images/capture.jpg"
MODEL = "best.pt"

# Ambang keputusan & ambang mentah untuk logging
DECISION_CONF = float(os.environ.get("CONF_THRESHOLD", "0.85"))
RAW_CONF      = float(os.environ.get("RAW_CONF", "0.10"))
IMGSZ         = int(os.environ.get("IMGSZ", "320"))

POSITIVE_LABELS = {"monkey", "monyet", "beruk"}

print(f"Loading model: {MODEL} | DECISION_CONF={DECISION_CONF} RAW_CONF={RAW_CONF} IMGSZ={IMGSZ}", flush=True)
model = YOLO(MODEL)

print("Running inference on:", IMG, flush=True)
results = model(IMG, conf=RAW_CONF, imgsz=IMGSZ)

best_conf = 0.0
best_label = ""
any_detection = False

for r in results:
    for box in r.boxes:
        any_detection = True
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        score = float(box.conf[0])
        print(f"Detected: {label} ({score:.3f})", flush=True)
        if label.lower() in POSITIVE_LABELS and score > best_conf:
            best_conf = score
            best_label = label

if not any_detection:
    print("Tiada objek dikesan walaupun pada RAW_CONF rendah.", flush=True)

detected = (best_conf >= DECISION_CONF)
print(f"Best positive: {best_label or '-'} | conf={best_conf:.3f} | threshold={DECISION_CONF:.2f}", flush=True)

payload_dict = {
    "monkey": detected,
    "conf": round(best_conf, 3),
    "threshold": DECISION_CONF
}
payload = json.dumps(payload_dict)
print("Keputusan:", payload, flush=True)

host = os.environ["MQTT_HOST"]
port = int(os.environ["MQTT_PORT"])
topic = os.environ["MQTT_TOPIC"]

print(f"MQTT target: {host}:{port} topic={topic}", flush=True)

# Serasi paho-mqtt 1.x dan 2.x
try:
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
except (AttributeError, TypeError):
    c = mqtt.Client()

c.connect(host, port, 60)
c.loop_start()

info = c.publish(topic, payload, qos=1)
info.wait_for_publish(timeout=15)
print("MQTT publish selesai", flush=True)

time.sleep(1)
c.loop_stop()
c.disconnect()

with open("result.json", "w") as f:
    f.write(payload)
