"""Pure stream logic, independent of MQTT, WebSockets and model runtime."""
from collections import OrderedDict, deque
from math import isfinite

SENSORS = ("temp", "hum", "co2")
FEATURES = ("Temperature", "Humidity", "CO2")
UNITS = {"temp": "°C", "hum": "%", "co2": "ppm"}
LOOKBACK = 12
HORIZON = 3
INTERVAL_MINUTES = 5
STEP_MS = INTERVAL_MINUTES * 60_000


def topic(device, channel):
    if not device or any(c in device for c in "/+#"):
        raise ValueError("Invalid MQTT device identifier")
    return f"greenhouse/{device}/{channel}"


def number(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected numeric sensor value or null")
    return float(value) if isfinite(value) else None


def identity(message):
    vals = tuple(message[k] for k in ("replay_id", "dataset", "compartment"))
    if not all(isinstance(v, str) and v for v in vals):
        raise ValueError("Invalid replay identity")
    return vals


def envelope(message):
    identity(message)
    seq, t = message["seq"], message["timestamp_ms"]
    if type(seq) is not int or seq < 0 or type(t) is not int:
        raise ValueError("Invalid sequence/timestamp")
    return {key: message[key] for key in
            ("replay_id", "dataset", "compartment", "seq", "timestamp_ms")}


class Assembler:
    """Join three independent sensor events by exact replay, index and time.

    Supports one active replay per device. QoS 1 duplicates are harmless;
    incomplete/out-of-order old samples are never invented. A new replay
    begins at seq=0 and retires the previous replay, keeping bounded memory.
    """
    def __init__(self, device, max_pending=64):
        self.device = device
        self.active = None
        self.retired = deque(maxlen=32)
        self.pending = OrderedDict()
        self.last_seq = -1
        self.last_t = None
        self.max_pending = max_pending

    def push(self, sensor, message):
        if sensor not in SENSORS or message.get("sensor") != sensor:
            raise ValueError("Sensor topic and payload disagree")
        base = envelope(message)
        key = identity(base)
        seq, t = base["seq"], base["timestamp_ms"]
        value = number(message["value"])
        if key in self.retired:
            return None
        if key != self.active:
            if self.active is not None:
                if seq != 0:
                    return None
                self.retired.append(self.active)
            self.active = key
            self.pending.clear()
            self.last_seq, self.last_t = -1, None
        if seq <= self.last_seq or (self.last_t is not None and t <= self.last_t):
            return None
        existing = self.pending.get(seq)
        if existing is None:
            existing = {"base": base, "values": {}}
            self.pending[seq] = existing
        if t != existing["base"]["timestamp_ms"]:
            raise ValueError("Conflicting timestamp for sample")
        if sensor in existing["values"] and existing["values"][sensor] != value:
            raise ValueError("Conflicting duplicate sensor value")
        existing["values"][sensor] = value
        while len(self.pending) > self.max_pending:
            self.pending.popitem(last=False)
        if len(existing["values"]) != len(SENSORS) or seq not in self.pending:
            return None
        values = {s: existing["values"][s] for s in SENSORS}
        self.last_seq, self.last_t = seq, t
        for old in list(self.pending):
            if old <= seq:
                self.pending.pop(old)
        return dict(base, type="sample", device=self.device, values=values,
                    valid=all(v is not None for v in values.values()))


class LookbackBuffer:
    """Online version of the training input-window rule; never reads future rows."""
    def __init__(self, lookback=LOOKBACK, horizon=HORIZON, interval_minutes=INTERVAL_MINUTES):
        self.lookback = lookback
        self.horizon = horizon
        self.step_ms = interval_minutes * 60_000
        self.rows = deque(maxlen=lookback)
        self.active = None
        self.retired = deque(maxlen=32)
        self.last_seq = None
        self.last_t = None

    def push(self, sample):
        base = envelope(sample)
        key = identity(base)
        seq, t = base["seq"], base["timestamp_ms"]
        values = [number(sample["values"][s]) for s in SENSORS]
        if key in self.retired:
            return None
        if key != self.active:
            if self.active is not None:
                self.retired.append(self.active)
            self.active = key
            self.rows.clear()
            self.last_seq = self.last_t = None
        if self.last_seq is not None and (seq <= self.last_seq or t <= self.last_t):
            return None
        if self.last_seq is not None and (seq != self.last_seq + 1 or t != self.last_t + self.step_ms):
            self.rows.clear()
        self.last_seq, self.last_t = seq, t
        if any(v is None for v in values):
            self.rows.clear()
            state = "invalid"
        else:
            self.rows.append(values)
            state = "ready" if len(self.rows) == self.lookback else "warming_up"
        result = dict(base, type="forecast", device=sample["device"],
                      target_ms=t + self.horizon * self.step_ms,
                      lookback=self.lookback, horizon=self.horizon,
                      interval_minutes=self.step_ms // 60_000,
                      window_count=len(self.rows), state=state,
                      predictions=None, latency_ms=None)
        return result, list(self.rows) if state == "ready" else None
