"""Replay Wageningen data as three independent MQTT sensor publishers."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import math
import threading
import time
import uuid

from protocol import FEATURES, SENSORS, topic
from mqtt_client import broker, create_client, publish


def parse_time(raw):
    # Prepared CSV timestamps may be timezone-naive. Treat these as dataset
    # clock time in UTC for transport; no conversion to replay wall time.
    date = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    return int(date.timestamp() * 1000)


def parse_value(raw):
    if raw is None or not raw.strip():
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def read_rows(path, compartment=None):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        if not reader.fieldnames:
            raise ValueError("Empty CSV")
        reader.fieldnames = [h.strip() for h in reader.fieldnames]
        missing = set(("Timestamp", "Compartment", *FEATURES)) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        rows = list(reader)
    if any(not (r.get("Compartment") or "").strip() for r in rows):
        raise ValueError("Missing compartment label")
    compartments = sorted({r["Compartment"].strip() for r in rows})
    if compartment is None:
        if len(compartments) != 1:
            raise ValueError(f"Choose --compartment from {compartments}")
        compartment = compartments[0]
    if compartment not in compartments:
        raise ValueError(f"{compartment!r} not in {compartments}")
    series = [(parse_time(r["Timestamp"]), {s: parse_value(r[f]) for s, f in zip(SENSORS, FEATURES)})
              for r in rows if r["Compartment"].strip() == compartment]
    series.sort(key=lambda x: x[0])
    if len({t for t, _ in series}) != len(series):
        raise ValueError("Duplicate timestamps within selected compartment")
    return compartment, series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--dataset", required=True, help="e.g. first_edition")
    parser.add_argument("--compartment", help="Required when CSV contains multiple compartments")
    parser.add_argument("--device", default="greenhouse-edge-01")
    parser.add_argument("--tick-seconds", type=float, default=2.2,
                        help="Replay wall-clock delay per source observation; use 300 for real time")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.tick_seconds < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Tick must be nonnegative; limit must be positive")
    compartment, series = read_rows(args.csv, args.compartment)
    if args.limit is not None:
        series = series[:args.limit]
    if not series:
        raise ValueError("No observations selected")
    replay_id = uuid.uuid4().hex
    # Each simulated sensor has an independent MQTT client connection.
    clients, started = {}, []
    try:
        for sensor in SENSORS:
            ready = threading.Event()
            client = create_client(f"sensor-{sensor}")
            def connected(client, userdata, flags, reason_code, properties, event=ready):
                if not reason_code.is_failure:
                    event.set()
            client.on_connect = connected
            client.connect(*broker())
            client.loop_start()
            started.append(client)
            if not ready.wait(10):
                raise TimeoutError(f"Could not connect sensor {sensor} to MQTT")
            clients[sensor] = client
        print(f"Replaying {args.dataset}/{compartment}, {len(series)} rows, id={replay_id}", flush=True)
        for seq, (t, values) in enumerate(series):
            for sensor in SENSORS:
                publish(clients[sensor], topic(args.device, f"sensor/{sensor}"),
                        dict(replay_id=replay_id, dataset=args.dataset,
                             compartment=compartment, seq=seq, timestamp_ms=t,
                             sensor=sensor, value=values[sensor]), wait=True)
            print(f"seq={seq} {datetime.fromtimestamp(t/1000, timezone.utc).isoformat()} {values}", flush=True)
            if seq < len(series) - 1:
                time.sleep(args.tick_seconds)
    except KeyboardInterrupt:
        print("Replay stopped")
    finally:
        for client in started:
            client.disconnect()
            client.loop_stop()


if __name__ == "__main__":
    main()
