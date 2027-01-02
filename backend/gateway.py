"""MQTT aggregation gateway and read-only FastAPI WebSocket bridge."""
import asyncio
from collections import deque
from contextlib import asynccontextmanager
import json
import logging
import os

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from protocol import Assembler, SENSORS, topic, identity
from mqtt_client import broker, create_client, publish

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("gateway")
DEVICE = os.getenv("GREENHOUSE_DEVICE", "greenhouse-edge-01")


class Bridge:
    def __init__(self):
        self.assembler = Assembler(DEVICE)
        self.history = deque(maxlen=240)
        self.clients = set()
        self.connected = False
        self.active = None

    def snapshot(self):
        return {"type": "snapshot", "mqtt_connected": self.connected,
                "messages": list(self.history)}

    def fanout(self, message, remember=True):
        if remember:
            self.history.append(message)
        for queue in self.clients.copy():
            if queue.full():
                # Replace backlog with a fresh snapshot for slow clients.
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(self.snapshot())
            else:
                queue.put_nowait(message)

    def status(self, value):
        self.connected = value
        self.fanout({"type": "status", "mqtt_connected": value}, remember=False)

    def accept_sample(self, sample):
        key = identity(sample)
        if key != self.active:
            self.active = key
            self.history.clear()
        self.fanout(sample)

    def accept_forecast(self, forecast):
        if forecast.get("type") != "forecast" or identity(forecast) != self.active:
            return
        if forecast.get("device") != DEVICE:
            return
        self.fanout(forecast)


@asynccontextmanager
async def lifespan(app):
    bridge = Bridge()
    app.state.bridge = bridge
    loop = asyncio.get_running_loop()
    client = create_client("gateway")

    def on_connect(c, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("Broker connection refused: %s", reason_code)
            return
        c.subscribe([(topic(DEVICE, "sensor/+"), 1), (topic(DEVICE, "forecast"), 1)])

    def on_subscribe(c, userdata, mid, reason_codes, properties):
        loop.call_soon_threadsafe(bridge.status, not any(r.is_failure for r in reason_codes))

    def on_disconnect(c, userdata, flags, reason_code, properties):
        loop.call_soon_threadsafe(bridge.status, False)

    def process(message_topic, payload):
        try:
            data = json.loads(payload)
            if message_topic == topic(DEVICE, "forecast"):
                bridge.accept_forecast(data)
                return
            sensor = message_topic.rsplit("/", 1)[-1]
            if sensor not in SENSORS:
                return
            sample = bridge.assembler.push(sensor, data)
            if sample is not None:
                bridge.accept_sample(sample)
                publish(client, topic(DEVICE, "sample"), sample)
                log.info("Sample %s valid=%s", sample["seq"], sample["valid"])
        except Exception:
            log.exception("Rejected/failed MQTT event")

    def on_message(c, userdata, message):
        loop.call_soon_threadsafe(process, message.topic, bytes(message.payload))

    client.on_connect = on_connect
    client.on_subscribe = on_subscribe
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    client.connect_async(*broker())
    client.loop_start()
    try:
        yield
    finally:
        client.disconnect()
        client.loop_stop()


app = FastAPI(title="Greenhouse MQTT gateway", lifespan=lifespan)


@app.get("/health")
async def health():
    bridge = app.state.bridge
    return {"mqtt_connected": bridge.connected, "device": DEVICE,
            "websocket_clients": len(bridge.clients), "buffered_events": len(bridge.history)}


@app.websocket("/ws")
async def websocket_feed(ws: WebSocket):
    # Local-only demo. No browser-to-MQTT commands are accepted.
    allowed_origins = set(os.getenv("WS_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000").split(","))
    origin = ws.headers.get("origin")
    if origin and origin not in allowed_origins:
        await ws.close(code=1008)
        return
    await ws.accept()
    bridge = app.state.bridge
    queue = asyncio.Queue(maxsize=256)
    bridge.clients.add(queue)
    queue.put_nowait(bridge.snapshot())

    async def sender():
        while True:
            await ws.send_json(await queue.get())

    async def receiver():
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            # Deliberately ignore inbound application commands.

    tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    except WebSocketDisconnect:
        pass
    finally:
        bridge.clients.discard(queue)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
