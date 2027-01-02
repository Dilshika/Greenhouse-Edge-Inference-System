"""Shared paho-mqtt 2.x setup for local development."""
import json
import os
import uuid


def create_client(prefix):
    import paho.mqtt.client as mqtt
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                         client_id=f"{prefix}-{uuid.uuid4().hex[:10]}")
    if os.getenv("MQTT_USERNAME"):
        client.username_pw_set(os.environ["MQTT_USERNAME"], os.getenv("MQTT_PASSWORD"))
    client.reconnect_delay_set(min_delay=1, max_delay=20)
    client.max_queued_messages_set(1000)
    return client


def broker():
    return os.getenv("MQTT_HOST", "127.0.0.1"), int(os.getenv("MQTT_PORT", "1883"))


def publish(client, topic, payload, wait=False):
    info = client.publish(topic, json.dumps(payload, allow_nan=False), qos=1, retain=False)
    if info.rc != 0:
        raise RuntimeError(f"MQTT publish failed (code {info.rc}): {topic}")
    if wait:
        info.wait_for_publish(timeout=10)
        if not info.is_published():
            raise TimeoutError(f"No broker acknowledgement: {topic}")
