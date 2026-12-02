"""
app.py - FastAPI backend for SAE J1939 Dual-Branch IDS.
Serves the vintage web UI, runs Keras inference (ae_dual.keras + clf.keras),
replays demo_signals CSVs, and ingests live ESP32 Wi-Fi + Arduino Serial data.

 to activate

.\.venv\Scripts\Activate.ps1

http://127.0.0.1:8000 

"""
import csv
import json
import math
import os
import re
import socket
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import List, Optional

import keras
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    serial = None

import j1939_common as C

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DEMO_ROOT_DIR = BASE_DIR / "demo_signals"
DEMO_CSV_DIR = DEMO_ROOT_DIR / "replay" if (DEMO_ROOT_DIR / "replay").exists() else DEMO_ROOT_DIR

# ---------------------------------------------------------------------------
# Load Trained Models & Frozen Calibration
# ---------------------------------------------------------------------------
with open(BASE_DIR / "dataset_artifacts.json", "r") as f:
    ARTIFACTS = json.load(f)

with open(BASE_DIR / "calibration.json", "r") as f:
    CALIB = json.load(f)

CARDS = C.cat_cardinalities(ARTIFACTS)
Q_NORM = {
    "med": np.array(CALIB["med"], dtype="float32"),
    "iqr": np.array(CALIB["iqr"], dtype="float32"),
}
THRESH_HYBRID = float(CALIB["thresholds"]["hybrid"])
THRESH_MEAN = float(CALIB["thresholds"]["ae_mean"])

print("[IDS] Loading ae_dual.keras and clf.keras ...")
AE_MODEL = keras.models.load_model(
    BASE_DIR / "ae_dual.keras",
    custom_objects={"PositionalEncoding": C.PositionalEncoding},
)
CLF_MODEL = keras.models.load_model(
    BASE_DIR / "clf.keras",
    custom_objects={"PositionalEncoding": C.PositionalEncoding},
)
print(f"[IDS] Models loaded. Hybrid threshold = {THRESH_HYBRID:.4f}")

DEFAULT_FAMILIES = {
    0: "Normal",
    1: "RequestOverload",
    2: "MaliciousRTS",
    3: "ConnExhaustion",
    4: "BAMBlock",
    5: "MemLeakCTS1",
    6: "MemLeakCTS2",
    7: "EOMInterrupt",
    8: "AbortInterrupt",
    9: "OOM_BAM",
    10: "OOM_RTS",
    11: "OverwriteDT",
}


def get_family_name(fid: int) -> str:
    for key in ("family_names", "id_to_family", "families", "label_map"):
        if key in ARTIFACTS:
            m = ARTIFACTS[key]
            if isinstance(m, list) and 0 <= fid < len(m):
                return str(m[fid])
            if isinstance(m, dict) and str(fid) in m:
                return str(m[str(fid)])
    return DEFAULT_FAMILIES.get(fid, f"Attack_Family_{fid}")


# ---------------------------------------------------------------------------
# SAE J1939 Helpers & Transport Protocol State Tracker
# ---------------------------------------------------------------------------
def encode_spn190_rpm(physical_rpm: float):
    """SAE J1939 PGN 0xF004 / SPN 190: res=0.125 rpm/bit, offset=0, range=0..8031.875."""
    clamped = max(0.0, min(float(physical_rpm), 8031.875))
    raw = int(round(clamped / 0.125))
    return raw & 0xFF, (raw >> 8) & 0xFF


def parse_j1939_id(can_id: int):
    prio = (can_id >> 26) & 0x7
    pf = (can_id >> 16) & 0xFF
    ps = (can_id >> 8) & 0xFF
    sa = can_id & 0xFF
    if pf < 240:
        pgn = pf << 8
        da = ps
    else:
        pgn = (pf << 8) | ps
        da = 0xFF
    return prio, pgn, sa, da


def lookup_vocab(vocab_key: str, raw_val: int, max_card: int) -> int:
    vocab = ARTIFACTS.get(vocab_key)
    if isinstance(vocab, dict):
        idx = vocab.get(str(raw_val), vocab.get(raw_val, 1))
        return int(min(max(idx, 0), max_card - 1))
    return int(raw_val % max_card)


def frames_to_tensors(frames: List[dict]):
    T = 32
    if len(frames) < T:
        frames = frames + [frames[-1]] * (T - len(frames))
    frames = frames[-T:]

    cat = np.zeros((T, 6), dtype="int32")
    num_p = np.zeros((T, 8), dtype="float32")
    num_t = np.zeros((T, 7), dtype="float32")
    viol = np.zeros((T,), dtype="int32")
    viol_reasons = []

    pgns = [parse_j1939_id(f["id"])[1] for f in frames]
    pgn_counts = Counter(pgns)

    last_t = None
    last_pgn_t = {}
    active_sessions = {}
    req_burst = 0

    for i, f in enumerate(frames):
        t_us = int(f["t_us"])
        can_id = int(f["id"])
        dlc = int(f.get("dlc", 8))
        data = list(f.get("data", [0] * 8))[:8]
        if len(data) < 8:
            data += [0] * (8 - len(data))

        prio, pgn, sa, da = parse_j1939_id(can_id)
        is_tp_cm = 1.0 if pgn == 0xEC00 else 0.0
        is_tp_dt = 1.0 if pgn == 0xEB00 else 0.0
        is_req = 1.0 if pgn == 0xEA00 else 0.0

        tp_ctrl = 0
        tp_seq = 0.0
        tp_size = 0.0
        tp_pkts = 0.0
        tp_next = 0.0
        req_pgn = 0
        v_mask = 0

        if is_tp_cm:
            ctrl = data[0]
            ctrl_map = {16: 1, 17: 2, 19: 3, 32: 4, 255: 5}
            tp_ctrl = ctrl_map.get(ctrl, 0)
            msg_bytes = data[1] | (data[2] << 8)
            total_pkts = data[3]
            tp_size = min(msg_bytes / 1785.0, 2.0)
            tp_pkts = min(total_pkts / 255.0, 1.0)
            tp_next = data[4] / 255.0

            if ctrl == 16:  # RTS
                expected_pkts = math.ceil(msg_bytes / 7.0) if msg_bytes > 0 else 0
                if msg_bytes < 9 or total_pkts == 0 or total_pkts != expected_pkts:
                    v_mask |= 1
                    viol_reasons.append(f"Frame {i}: Malformed RTS (bytes={msg_bytes}, pkts={total_pkts})")
                if len(active_sessions) >= 4:
                    v_mask |= 2
                    viol_reasons.append(f"Frame {i}: Connection Exhaustion / OOM RTS ({len(active_sessions)} open)")
                active_sessions[(sa, da)] = {"pkts": total_pkts, "expected_seq": 1, "mode": "RTS"}
            elif ctrl == 32:  # BAM
                if msg_bytes > 1785 or total_pkts > 200:
                    v_mask |= 4
                    viol_reasons.append(f"Frame {i}: OOM via BAM (bytes={msg_bytes}, pkts={total_pkts})")
                active_sessions[(sa, 0xFF)] = {"pkts": total_pkts, "expected_seq": 1, "mode": "BAM"}
            elif ctrl == 17:  # CTS
                if (da, sa) not in active_sessions and (sa, da) not in active_sessions:
                    v_mask |= 8
                    viol_reasons.append(f"Frame {i}: Unsolicited CTS (MemLeak/Session spoof)")
            elif ctrl in (19, 255):  # EOM / Abort
                sess = active_sessions.pop((da, sa), active_sessions.pop((sa, da), None))
                if sess is None:
                    v_mask |= 16
                    viol_reasons.append(f"Frame {i}: Unexpected {'EOM_ACK' if ctrl == 19 else 'ABORT'} interruption")

        elif is_tp_dt:
            seq = data[0]
            tp_seq = seq / 255.0
            sess = active_sessions.get((sa, da)) or active_sessions.get((sa, 0xFF))
            if sess is None:
                v_mask |= 32
                viol_reasons.append(f"Frame {i}: Orphan TP.DT seq={seq} without active TP.CM")
            else:
                if seq != sess["expected_seq"]:
                    v_mask |= 64
                    viol_reasons.append(f"Frame {i}: TP.DT sequence mismatch (got {seq}, expected {sess['expected_seq']})")
                sess["expected_seq"] = seq + 1

        elif is_req:
            req_pgn = data[0] | (data[1] << 8) | (data[2] << 16)
            req_burst += 1
            if req_burst > 8:
                v_mask |= 128
                if req_burst == 9:
                    viol_reasons.append(f"Frame {i}: High-rate PGN Request Overload burst")

        dt = max(1, t_us - last_t) if last_t is not None else 5000
        last_t = t_us
        dt_same = max(1, t_us - last_pgn_t[pgn]) if pgn in last_pgn_t else 20000
        last_pgn_t[pgn] = t_us

        log_iat = (math.log1p(dt) - 8.2) / 1.8
        log_iat_same = (math.log1p(dt_same) - 9.5) / 1.8
        period_dev = (dt_same - 20000.0) / 20000.0
        payload_mean = float(np.mean(data)) / 255.0
        counts = np.bincount(data, minlength=256)
        probs = counts[counts > 0] / 8.0
        payload_ent = float(-np.sum(probs * np.log2(probs))) / 3.0
        ff_frac = sum(1 for b in data if b == 0xFF) / 8.0
        pgn_freq = pgn_counts[pgn] / float(T)

        cat[i] = [
            lookup_vocab("pgn_vocab", pgn, CARDS[0]),
            lookup_vocab("sa_vocab", sa, CARDS[1]),
            min(da, CARDS[2] - 1),
            min(prio, CARDS[3] - 1),
            min(tp_ctrl, CARDS[4] - 1),
            lookup_vocab("req_pgn_vocab", req_pgn, CARDS[5]),
        ]
        num_p[i] = [dlc / 8.0, is_tp_cm, is_tp_dt, is_req, tp_seq, tp_size, tp_pkts, tp_next]
        num_t[i] = [log_iat, log_iat_same, period_dev, payload_mean, payload_ent, ff_frac, pgn_freq]
        viol[i] = v_mask

    return cat, num_p, num_t, viol, viol_reasons[:6]


def run_inference_on_frames(frames: List[dict], source_label: str):
    t0 = time.perf_counter()
    cat, num_p, num_t, viol, viol_reasons = frames_to_tensors(frames)
    batch = {
        "cat": cat[None, ...],
        "num_p": num_p[None, ...],
        "num_t": num_t[None, ...],
        "viol": viol[None, ...],
    }

    E = C.per_frame_errors(AE_MODEL, batch, batch_size=1)
    scores = C.window_scores(E, Q_NORM)
    ae_mean = float(scores["ae_mean"][0])
    ae_max = float(scores["ae_max"][0])
    hybrid = float(scores["hybrid"][0])
    tp_viol = bool(np.max(viol) > 0)
    is_attack = hybrid > THRESH_HYBRID

    family_id = 0
    family_name = "Normal"
    clf_conf = 1.0 - min(ae_mean / max(THRESH_HYBRID * 2.0, 1.0), 0.99)

    if is_attack:
        logits = CLF_MODEL.predict(C.xs(batch), batch_size=1, verbose=0)[0]
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        idx = int(np.argmax(probs))
        family_id = idx + 1 if len(probs) <= 11 else idx
        family_name = get_family_name(family_id)
        clf_conf = float(probs[idx])

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    preview = []
    for f in frames[-8:]:
        prio, pgn, sa, da = parse_j1939_id(int(f["id"]))
        hex_data = " ".join(f"{b:02X}" for b in f["data"][:8])
        preview.append({
            "t_us": int(f["t_us"]),
            "id_hex": f"0x{int(f['id']):08X}",
            "pgn_hex": f"0x{pgn:04X}",
            "sa": f"0x{sa:02X}",
            "da": f"0x{da:02X}",
            "dlc": int(f.get("dlc", 8)),
            "data_hex": hex_data,
        })

    return {
        "source": source_label,
        "verdict": "INTRUSION DETECTED" if is_attack else "NORMAL TRAFFIC",
        "is_attack": is_attack,
        "hybrid_score": round(hybrid, 4),
        "ae_mean_score": round(ae_mean, 4),
        "ae_max_score": round(ae_max, 4),
        "threshold": round(THRESH_HYBRID, 4),
        "tp_violation": tp_viol,
        "tp_reasons": viol_reasons,
        "predicted_family_id": family_id,
        "predicted_family": family_name,
        "confidence": round(clf_conf * 100.0, 2),
        "latency_ms": latency_ms,
        "frames_analyzed": len(frames),
        "sample_frames": preview,
    }


# ---------------------------------------------------------------------------
# Flexible CSV Replay Loader & Built-in Synthetic Fallbacks
# ---------------------------------------------------------------------------
def parse_csv_row_flexible(row: dict, idx: int) -> Optional[dict]:
    """Parses J1939 CSV rows regardless of column naming or 0x prefix."""
    low = {k.strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}

    t_raw = low.get("t_us") or low.get("timestamp") or low.get("time_us") or low.get("time") or low.get("ts")
    try:
        t_val = float(t_raw) if t_raw not in (None, "") else idx * 5000.0
        t_us = int(t_val * 1_000_000) if 0 < t_val < 100_000 else int(t_val)
    except Exception:
        t_us = idx * 5000

    id_raw = low.get("can_id") or low.get("id") or low.get("arbitration_id") or low.get("canid")
    if not id_raw:
        return None
    try:
        s = str(id_raw).strip()
        if s.lower().startswith("0x") or any(c in "abcdefABCDEF" for c in s) or len(s) == 8:
            can_id = int(s, 16)
        else:
            can_id = int(s)
    except Exception:
        return None

    try:
        dlc = int(low.get("dlc", 8))
    except Exception:
        dlc = 8

    payload_str = low.get("data") or low.get("payload") or low.get("data_hex") or low.get("bytes")
    if payload_str:
        parts = re.findall(r"[0-9A-Fa-f]{2}", str(payload_str))
        data = [int(x, 16) for x in parts[:8]]
    else:
        data = []
        for k in range(8):
            val = low.get(f"d{k}") or low.get(f"b{k}") or low.get(f"byte{k}") or low.get(f"data{k}") or "0"
            try:
                data.append(int(str(val), 16))
            except Exception:
                data.append(0)

    if len(data) < 8:
        data += [0] * (8 - len(data))
    return {"t_us": t_us, "id": can_id, "dlc": dlc, "data": data[:8]}


def build_demo_frames(scenario_id: str) -> List[dict]:
    """Built-in synthetic J1939 fallback generators (matches substrings case-insensitively)."""
    key = scenario_id.lower()
    frames = []
    t = 100000
    normal_ids = [0x0CF00400, 0x18FEF100, 0x18FECA00, 0x18FE6C17, 0x0CF00300]
    for i in range(32):
        t += 4800 + (i % 3) * 150
        cid = normal_ids[i % len(normal_ids)]
        frames.append({"t_us": t, "id": cid, "dlc": 8, "data": [0x10 + i, 0x22, 0x7D, 0x80, 0x00, 0xFF, 0xFF, 0xFF]})

    if "normal" in key:
        return frames

    if "request" in key or "overload" in key:
        t = 100000
        return [
            {"t_us": t + i * 220, "id": 0x18EAFF21, "dlc": 3, "data": [0xEC, 0xFE, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]}
            for i in range(32)
        ]

    if "exhaustion" in key or "conn" in key:
        for i in range(10, 26):
            frames[i] = {"t_us": frames[i]["t_us"], "id": 0x18EC0000 | (0x20 + i), "dlc": 8,
                         "data": [0x10, 0x20, 0x00, 0x05, 0xFF, 0xCA, 0xFE, 0x00]}
        return frames

    if "oom" in key and "rts" in key:
        for i in range(6, 28):
            frames[i] = {"t_us": frames[i]["t_us"] - 3800, "id": 0x18EC0044, "dlc": 8,
                         "data": [0x10, 0xF0, 0x06, 0xF9, 0xFF, 0xCA, 0xFE, 0x00]}
        return frames

    if "oom" in key or "bam" in key:
        for i in range(8, 28):
            frames[i] = {"t_us": frames[i]["t_us"] - 3500, "id": 0x18ECFF33, "dlc": 8,
                         "data": [0x20, 0xFF, 0x06, 0xFA, 0xFF, 0xCA, 0xFE, 0x00]}
        return frames

    if "rts" in key:
        frames[16] = {"t_us": frames[16]["t_us"], "id": 0x18EC0021, "dlc": 8,
                      "data": [0x10, 0x12, 0x00, 0x02, 0xFF, 0xCA, 0xFE, 0x00]}
        return frames

    if "eom" in key or "abort" in key:
        frames[14] = {"t_us": frames[14]["t_us"], "id": 0x18EC0021, "dlc": 8,
                      "data": [0x13, 0x14, 0x00, 0x03, 0xFF, 0xCA, 0xFE, 0x00]}
        frames[18] = {"t_us": frames[18]["t_us"], "id": 0x18EC0021, "dlc": 8,
                      "data": [0xFF, 0x01, 0xFF, 0xFF, 0xFF, 0xCA, 0xFE, 0x00]}
        return frames

    if "overwrite" in key or "dt" in key:
        frames[15] = {"t_us": frames[15]["t_us"], "id": 0x18EBFF21, "dlc": 8,
                      "data": [0x04, 0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33]}
        return frames

    return frames


def find_csv_by_substring(prefix: str) -> Optional[Path]:
    if not DEMO_ROOT_DIR.exists():
        return None
    target = prefix.lower()
    all_csvs = sorted(DEMO_ROOT_DIR.rglob("*.csv"))
    # Prefer exact stem match first, then substring match
    for p in all_csvs:
        if p.stem.lower() == target:
            return p
    for p in all_csvs:
        if target in p.name.lower():
            return p
    return None


def evaluate_full_csv_replay(scenario_prefix: str, source_label: str):
    """Locates the CSV in demo_signals/, parses all frames, and scores all windows in ONE batch."""
    t0 = time.perf_counter()
    csv_path = find_csv_by_substring(scenario_prefix)
    if not csv_path:
        print(f"[CSV WARN] No CSV matching '{scenario_prefix}' under {DEMO_ROOT_DIR} — using synthetic fallback")
        return run_inference_on_frames(build_demo_frames(scenario_prefix), f"{source_label} [SYNTHETIC]")

    loaded = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        for idx, row in enumerate(reader):
            parsed = parse_csv_row_flexible(row, idx)
            if parsed:
                loaded.append(parsed)

    print(f"[CSV] {csv_path.name} | headers={headers} | parsed={len(loaded)} frames")
    if len(loaded) < 32:
        return run_inference_on_frames(build_demo_frames(scenario_prefix), f"{source_label} [FALLBACK]")

    # Build sliding 32-frame windows (stride 16) and score them all in ONE Keras call
    windows = [loaded[i : i + 32] for i in range(0, len(loaded) - 31, 16)]
    cats, num_ps, num_ts, viols, reasons_list = [], [], [], [], []
    for w in windows:
        c, np_, nt, v, r = frames_to_tensors(w)
        cats.append(c)
        num_ps.append(np_)
        num_ts.append(nt)
        viols.append(v)
        reasons_list.append(r)

    batch = {
        "cat": np.stack(cats, axis=0),
        "num_p": np.stack(num_ps, axis=0),
        "num_t": np.stack(num_ts, axis=0),
        "viol": np.stack(viols, axis=0),
    }

    E = C.per_frame_errors(AE_MODEL, batch, batch_size=len(windows))
    scores = C.window_scores(E, Q_NORM)
    best_idx = int(np.argmax(scores["hybrid"]))

    ae_mean = float(scores["ae_mean"][best_idx])
    ae_max = float(scores["ae_max"][best_idx])
    hybrid = float(scores["hybrid"][best_idx])
    tp_viol = bool(np.max(batch["viol"][best_idx]) > 0)
    is_attack = hybrid > THRESH_HYBRID

    family_id = 0
    family_name = "Normal"
    clf_conf = 1.0 - min(ae_mean / max(THRESH_HYBRID * 2.0, 1.0), 0.99)

    if is_attack:
        best_batch = {k: v[best_idx : best_idx + 1] for k, v in batch.items()}
        logits = CLF_MODEL.predict(C.xs(best_batch), batch_size=1, verbose=0)[0]
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        idx = int(np.argmax(probs))
        family_id = idx + 1 if len(probs) <= 11 else idx
        family_name = get_family_name(family_id)
        clf_conf = float(probs[idx])

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    preview = []
    for f in windows[best_idx][-8:]:
        prio, pgn, sa, da = parse_j1939_id(int(f["id"]))
        hex_data = " ".join(f"{b:02X}" for b in f["data"][:8])
        preview.append({
            "t_us": int(f["t_us"]),
            "id_hex": f"0x{int(f['id']):08X}",
            "pgn_hex": f"0x{pgn:04X}",
            "sa": f"0x{sa:02X}",
            "da": f"0x{da:02X}",
            "dlc": int(f.get("dlc", 8)),
            "data_hex": hex_data,
        })

    return {
        "source": f"{source_label} [{csv_path.name}]",
        "verdict": "INTRUSION DETECTED" if is_attack else "NORMAL TRAFFIC",
        "is_attack": is_attack,
        "hybrid_score": round(hybrid, 4),
        "ae_mean_score": round(ae_mean, 4),
        "ae_max_score": round(ae_max, 4),
        "threshold": round(THRESH_HYBRID, 4),
        "tp_violation": tp_viol,
        "tp_reasons": reasons_list[best_idx],
        "predicted_family_id": family_id,
        "predicted_family": family_name,
        "confidence": round(clf_conf * 100.0, 2),
        "latency_ms": latency_ms,
        "frames_analyzed": len(loaded),
        "sample_frames": preview,
    }

# ---------------------------------------------------------------------------
# Arduino IDE Serial Line Parser & Live Background Reader
# ---------------------------------------------------------------------------
def parse_arduino_line(line: str, fallback_t_us: int) -> Optional[dict]:
    line = line.strip()
    if not line or line.startswith("#"):
        return None

    m = re.search(r"ID[:=]\s*(?:0x)?([0-9A-Fa-f]+).*?DLC[:=]\s*(\d+).*?DATA[:=]\s*(.+)", line, re.IGNORECASE)
    if m:
        can_id = int(m.group(1), 16)
        dlc = int(m.group(2))
        bytes_hex = re.findall(r"[0-9A-Fa-f]{2}", m.group(3))
        data = [int(b, 16) for b in bytes_hex[:8]]
        return {"t_us": fallback_t_us, "id": can_id, "dlc": dlc, "data": data}

    parts = [p.strip() for p in line.split(",") if p.strip() != ""]
    if len(parts) >= 4:
        try:
            t_us = int(float(parts[0]))
            id_str = parts[1]
            can_id = int(id_str, 16) if id_str.lower().startswith("0x") or any(c in "abcdefABCDEF" for c in id_str) else int(id_str)
            dlc = int(parts[2])
            if len(parts) == 4:
                bytes_hex = re.findall(r"[0-9A-Fa-f]{2}", parts[3])
                data = [int(b, 16) for b in bytes_hex[:8]]
            else:
                data = [int(x, 16) for x in parts[3:11]]
            return {"t_us": t_us, "id": can_id, "dlc": dlc, "data": data}
        except ValueError:
            return None
    return None


class ArduinoSerialManager:
    def __init__(self):
        self.ser = None
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.port_name = ""
        self.baud = 115200
        self.buffer = deque(maxlen=32)
        self.raw_log = deque(maxlen=25)
        self.latest_result = None
        self.frames_rx = 0
        self.last_error = ""

    def connect(self, port: str, baud: int):
        if serial is None:
            raise HTTPException(status_code=400, detail="pyserial is not installed in this environment.")
        self.disconnect()
        try:
            self.ser = serial.Serial(port, baud, timeout=0.5)
            self.port_name = port
            self.baud = baud
            self.running = True
            self.last_error = ""
            self.buffer.clear()
            self.frames_rx = 0
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        except Exception as e:
            self.last_error = str(e)
            raise HTTPException(status_code=400, detail=f"Serial connect failed: {e}")

    def disconnect(self):
        self.running = False
        if self.ser and self.ser.is_open:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = None

    def _loop(self):
        while self.running and self.ser and self.ser.is_open:
            try:
                raw = self.ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw:
                    continue
                self.raw_log.append(raw)
                parsed = parse_arduino_line(raw, int(time.time() * 1_000_000) & 0xFFFFFFFF)
                if parsed:
                    self.buffer.append(parsed)
                    self.frames_rx += 1
                    if len(self.buffer) == 32 and self.frames_rx % 8 == 0:
                        self.latest_result = run_inference_on_frames(
                            list(self.buffer), f"Arduino Live ({self.port_name})"
                        )
            except Exception as e:
                self.last_error = str(e)
                time.sleep(0.2)


SERIAL_MGR = ArduinoSerialManager()

# ---------------------------------------------------------------------------
# FastAPI App & Endpoints
# ---------------------------------------------------------------------------
app = FastAPI(title="SAE J1939 Dual-Branch IDS Workbench")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class DemoRequest(BaseModel):
    scenario_id: str


class SerialConnectReq(BaseModel):
    port: str
    baud: int = 115200


class SerialTextReq(BaseModel):
    text: str


@app.get("/")
def serve_home():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/demo/scenarios")
def list_demo_scenarios():
    builtin = [
        {"id": "Normal_Engine_Cruise", "label": "Normal J1939 Engine & Brake Cruise", "tag": "BENIGN"},
        {"id": "RequestOverload", "label": "PGN Request Overload Flood", "tag": "DENSE ATTACK"},
        {"id": "Connection_Exhaustion", "label": "TP.CM Connection Exhaustion", "tag": "DENSE ATTACK"},
        {"id": "OOM_via_BAM", "label": "Out-of-Memory via BAM Flood", "tag": "DENSE ATTACK"},
        {"id": "OOM_via_RTS", "label": "Out-of-Memory via RTS Flood", "tag": "DENSE ATTACK"},
        {"id": "Malicious_RTS", "label": "Malicious RTS (Packet Count Mismatch)", "tag": "SPARSE ATTACK"},
        {"id": "EOM_Abort_Interrupt", "label": "EOM_ACK / Abort Session Interruption", "tag": "PROTOCOL ATTACK"},
        {"id": "Overwrite_DT", "label": "Orphan TP.DT Payload Overwrite", "tag": "SPARSE ATTACK"},
    ]
    if DEMO_ROOT_DIR.exists():
        for csv_file in sorted(DEMO_ROOT_DIR.rglob("*.csv")):
            builtin.append({
                "id": csv_file.stem,
                "label": f"CSV Replay: {csv_file.stem}",
                "tag": "LOCAL CSV",
            })
    return {"scenarios": builtin, "threshold": round(THRESH_HYBRID, 4)}


@app.post("/api/demo/run")
def run_demo(req: DemoRequest):
    if find_csv_by_substring(req.scenario_id):
        return evaluate_full_csv_replay(req.scenario_id, f"Demo Signal: {req.scenario_id}")
    frames = build_demo_frames(req.scenario_id)
    return run_inference_on_frames(frames, f"Demo Signal: {req.scenario_id}")


@app.get("/api/serial/ports")
def get_serial_ports():
    if serial is None:
        return {"ports": []}
    ports = [{"device": p.device, "desc": p.description} for p in serial.tools.list_ports.comports()]
    return {"ports": ports}


@app.post("/api/serial/connect")
def connect_serial(req: SerialConnectReq):
    SERIAL_MGR.connect(req.port, req.baud)
    return {"status": "connected", "port": req.port, "baud": req.baud}


@app.post("/api/serial/disconnect")
def disconnect_serial():
    SERIAL_MGR.disconnect()
    return {"status": "disconnected"}


@app.get("/api/serial/status")
def serial_status():
    return {
        "connected": bool(SERIAL_MGR.running and SERIAL_MGR.ser and SERIAL_MGR.ser.is_open),
        "port": SERIAL_MGR.port_name,
        "baud": SERIAL_MGR.baud,
        "frames_rx": SERIAL_MGR.frames_rx,
        "buffer_fill": len(SERIAL_MGR.buffer),
        "raw_log": list(SERIAL_MGR.raw_log),
        "latest_result": SERIAL_MGR.latest_result,
        "error": SERIAL_MGR.last_error,
    }


@app.post("/api/serial/ingest_text")
def ingest_serial_text(req: SerialTextReq):
    parsed = []
    t = 100000
    for line in req.text.splitlines():
        t += 4500
        f = parse_arduino_line(line, t)
        if f:
            parsed.append(f)
    if not parsed:
        raise HTTPException(status_code=400, detail="No valid J1939 frames parsed. Check the Arduino format.")
    return run_inference_on_frames(parsed, "Arduino IDE Serial Paste")


# ---------------------------------------------------------------------------
# ESP32 Wi-Fi Live Telemetry (Potentiometer) & Keypad Attack Trigger
# ---------------------------------------------------------------------------
ESP32_STATE = {
    "seq": 0,
    "rpm": 800,
    "mode": "IDLE",
    "last_seen": None,
    "latest_result": None,
}

# Substring mapping into demo_signals/ CSVs (matches regardless of scenario number)
KEYPAD_SCENARIO_MAP = {
    "0": "Normal_A",
    "1": "RequestOverload",       # Physical Key 7: DoS / Flooding
    "2": "Connection_Exhaustion", # Physical Key 8: TP Resource DoS
    "3": "OOM",                   # Physical Key 9: 1785B Buffer Exhaustion
    "4": "RTS_3to2",              # Physical Key C: 1-Frame Malicious RTS
}


class PotentiometerReq(BaseModel):
    rpm: int
    adc_raw: int


class KeypadTriggerReq(BaseModel):
    key: str


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


@app.post("/api/esp32/telemetry")
def esp32_potentiometer(req: PotentiometerReq):
    """Receives live potentiometer RPM from ESP32 and generates a clean 32-frame J1939 window."""
    lo, hi = encode_spn190_rpm(req.rpm)
    t = int(time.time() * 1_000_000) & 0xFFFFFFFF
    normal_ids = [0x0CF00400, 0x18FEF100, 0x18FECA00, 0x18FE6C17, 0x0CF00300]
    frames = []
    for i in range(32):
        t += 4800
        cid = normal_ids[i % len(normal_ids)]
        data = [0xF0, 0x7D, 0x7D, lo, hi, 0x00, 0xFF, 0xFF] if cid == 0x0CF00400 else [0x10, 0x22, 0x7D, 0x80, 0x00, 0xFF, 0xFF, 0xFF]
        frames.append({"t_us": t, "id": cid, "dlc": 8, "data": data})

    res = run_inference_on_frames(frames, f"ESP32 Potentiometer Live ({req.rpm} RPM)")
    ESP32_STATE.update({
        "seq": ESP32_STATE["seq"] + 1,
        "rpm": req.rpm,
        "mode": "NORMAL_STREAM",
        "last_seen": time.strftime("%H:%M:%S"),
        "latest_result": res,
    })
    return {"verdict": res["verdict"], "score": res["hybrid_score"]}


@app.post("/api/esp32/trigger")
def esp32_keypad_trigger(req: KeypadTriggerReq):
    """Receives keypad press from ESP32 and replays the matching 300-frame demo_signals CSV."""
    scenario = KEYPAD_SCENARIO_MAP.get(req.key)
    if not scenario:
        raise HTTPException(status_code=400, detail=f"Unmapped key '{req.key}'. Use keys 0-4.")

    res = evaluate_full_csv_replay(scenario, f"ESP32 Keypad [Key {req.key}]")
    ESP32_STATE.update({
        "seq": ESP32_STATE["seq"] + 1,
        "mode": f"ATTACK_KEY_{req.key}" if req.key != "0" else "NORMAL_RESET",
        "last_seen": time.strftime("%H:%M:%S"),
        "latest_result": res,
    })
    return {"verdict": res["verdict"], "family": res["predicted_family"], "score": res["hybrid_score"]}


@app.get("/api/esp32/latest")
def esp32_latest():
    return {**ESP32_STATE, "server_ip": get_lan_ip(), "server_port": int(os.environ.get("PORT", 8000))}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)