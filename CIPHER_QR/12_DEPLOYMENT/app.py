"""Offline defensive prototype (FastAPI). Upload a QR image -> offline decoding -> risk -> ALLOW/BLOCK/ABSTAIN + evidence trace.
Never opens, resolves or links decoded payloads. Run:  uvicorn app:app --port 8000  (from 12_DEPLOYMENT)"""
import html, json, sys, time
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "03_SRC"))
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from cipherqr import decoders as D, extras, features as FE
from cipherqr.invariant import CIPHERNet
from cipherqr.qrrender import to_model_input
from cipherqr.selective import SelectiveEngine

app = FastAPI(title="CIPHER-QR offline prototype")
DEC = D.available_decoders()
NET = CIPHERNet(meta_dim=8, rel_dim=len(D.REL_VEC_KEYS))
W = ROOT / "05_MODELS/CIPHERNet_ciml_reliability_aware.pt"
if W.exists(): NET.load_state_dict(torch.load(W, map_location="cpu"))
NET.eval()
CAL = json.loads((ROOT / "12_DEPLOYMENT/engine.json").read_text(encoding="utf-8")) if (ROOT / "12_DEPLOYMENT/engine.json").exists() else {"t_allow": 0.05, "t_block": 0.9, "T": 1.0}

@app.post("/scan")
async def scan(file: UploadFile = File(...)):
    t0 = time.perf_counter()
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"decision": "ABSTAIN", "abstention_reason": "unreadable_image"}
    d = D.decode_strategy(img, DEC, "sequential")
    pay = d["payload"]; ptype = D.payload_type(pay) if pay else "EMPTY"
    route = extras.route_payload(ptype)
    mask = np.array([[1, int(pay is not None), 0, 1]], np.float32)
    rel = (D.reliability_vector(d["features"])[None] if "laplacian_var" in d["features"] else np.zeros((1, len(D.REL_VEC_KEYS)), np.float32))
    batch = {"img": torch.tensor(to_model_input(img)[None, None]), "chars": torch.tensor(FE.encode_chars([pay or ""])),
             "ctx": torch.zeros(1, 512), "meta": torch.tensor(np.c_[mask[:, 1:2], np.zeros((1, 7))], dtype=torch.float32),
             "rel": torch.tensor(rel, dtype=torch.float32), "mask": torch.tensor(mask)}
    with torch.no_grad():
        logit = float(NET(batch)[0]) / CAL["T"]
    p = 1 / (1 + np.exp(-logit))
    dec = "ALLOW" if p < CAL["t_allow"] else "BLOCK" if p >= CAL["t_block"] else "ABSTAIN"
    if route != "URL_PIPELINE":
        dec = "ABSTAIN"
    return extras.evidence_report("upload", mask[0, :3].tolist(), {k: d["features"].get(k) for k in ("agreement", "n_success")}, p, p, dec,
                                  "" if dec != "ABSTAIN" else ("non_url_payload" if route != "URL_PIPELINE" else "uncertain_band"),
                                  ["decode_payload", "visual_model"], "CIPHERNet", (time.perf_counter() - t0) * 1e3, payload_type=ptype) | \
        {"payload_text_escaped": html.escape(pay or ""), "route": route}

@app.get("/", response_class=HTMLResponse)
def home():
    return "<h3>CIPHER-QR offline scanner</h3><form action='/scan' method='post' enctype='multipart/form-data'><input type='file' name='file'><input type='submit'></form><p>Payloads are shown as escaped text and never opened.</p>"
