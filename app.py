"""
321 Legendary — Backend de búsqueda facial
Requiere: pip install -r requirements.txt
Configurar: DRIVE_FOLDER_ID y GOOGLE_CREDENTIALS en .env o variables de entorno
"""

import os
import io
import json
import base64
import pickle
import tempfile
import threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import rawpy
from insightface.app import FaceAnalysis
from googleapiclient.discovery import build
from google.oauth2 import service_account
from googleapiclient.http import MediaIoBaseDownload
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)

# ── CONFIG ──────────────────────────────────────────────────────────────
DRIVE_FOLDER_ID  = os.environ.get("DRIVE_FOLDER_ID", "")
ADMIN_SECRET     = os.environ.get("ADMIN_SECRET", "changeme321")
CACHE_FILE       = os.environ.get("CACHE_FILE", "face_cache.pkl")
TOLERANCE        = float(os.environ.get("FACE_TOLERANCE", "0.35"))  # similitud coseno: 0.5=estricto / 0.3=permisivo

# ── CREDENCIALES GOOGLE ──────────────────────────────────────────────────
# Acepta base64 en GOOGLE_CREDENTIALS_JSON o GOOGLE_CREDENTIALS,
# o una ruta a archivo local (uso local).
def _resolve_credentials() -> str:
    for var in ("GOOGLE_CREDENTIALS_JSON", "GOOGLE_CREDENTIALS"):
        val = os.environ.get(var, "")
        if not val:
            continue
        # Si no es una ruta de archivo existente, asumir que es base64
        if not os.path.exists(val):
            try:
                decoded = base64.b64decode(val).decode("utf-8")
                tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
                tmp.write(decoded)
                tmp.flush()
                return tmp.name
            except Exception:
                continue
        return val
    return "credentials.json"

_CREDENTIALS_FILE = _resolve_credentials()

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
WORKERS      = int(os.environ.get("CACHE_WORKERS", "6"))
SAVE_EVERY   = 50   # guarda el caché cada N fotos procesadas

# InsightFace no es thread-safe; serializar todas sus llamadas
_face_lock = threading.Lock()

# Inicializar InsightFace una sola vez (modelo pesado)
_face_app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
_face_app.prepare(ctx_id=0, det_size=(640, 640))


# ── DRIVE ────────────────────────────────────────────────────────────────
def get_drive_service():
    creds = service_account.Credentials.from_service_account_file(
        _CREDENTIALS_FILE, scopes=DRIVE_SCOPES
    )
    return build("drive", "v3", credentials=creds)


def get_all_folder_ids(service, root_id: str) -> list:
    """Devuelve el ID raíz + todos los IDs de subcarpetas recursivamente."""
    folder_ids = [root_id]
    queue = [root_id]
    while queue:
        parent = queue.pop()
        page_token = None
        while True:
            resp = service.files().list(
                q=f"'{parent}' in parents and mimeType='application/vnd.google-apps.folder' and trashed=false",
                fields="nextPageToken, files(id, name)",
                pageSize=1000,
                pageToken=page_token,
            ).execute()
            for folder in resp.get("files", []):
                print(f"  Subcarpeta: {folder['name']}")
                folder_ids.append(folder["id"])
                queue.append(folder["id"])
            page_token = resp.get("nextPageToken")
            if not page_token:
                break
    return folder_ids


def list_photos_in_folder(service, folder_id: str) -> list:
    """Lista imágenes directas de una carpeta (sin recursión)."""
    photos, page_token = [], None
    while True:
        resp = service.files().list(
            q=f"'{folder_id}' in parents and mimeType contains 'image/' and trashed=false",
            fields="nextPageToken, files(id, name, webViewLink, thumbnailLink)",
            pageSize=1000,
            pageToken=page_token,
        ).execute()
        photos.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return photos


def list_drive_photos():
    """Lista todas las imágenes en la carpeta raíz y todas sus subcarpetas."""
    service    = get_drive_service()
    folder_ids = get_all_folder_ids(service, DRIVE_FOLDER_ID)
    print(f"  Carpetas encontradas: {len(folder_ids)}")

    all_photos = []
    seen_ids   = set()
    for fid in folder_ids:
        for photo in list_photos_in_folder(service, fid):
            if photo["id"] not in seen_ids:
                seen_ids.add(photo["id"])
                all_photos.append(photo)

    print(f"  Imágenes totales: {len(all_photos)}")
    return all_photos


RAW_EXTENSIONS = {".arw", ".cr2", ".cr3", ".nef", ".orf", ".raf", ".dng", ".rw2"}

def bytes_to_rgb(img_bytes: bytes, filename: str = "") -> np.ndarray:
    """Convierte bytes de imagen (incluyendo RAW) a array RGB."""
    ext = os.path.splitext(filename.lower())[1]
    if ext in RAW_EXTENSIONS:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(img_bytes)
            tmp_path = tmp.name
        try:
            with rawpy.imread(tmp_path) as raw:
                rgb = raw.postprocess(
                    use_camera_wb=True,
                    half_size=True,       # mitad de resolución, 4x más rápido
                    no_auto_bright=False,
                    output_bps=8,
                )
            return rgb
        finally:
            os.unlink(tmp_path)
    else:
        return np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))


def download_photo_bytes(service, file_id: str) -> bytes:
    req = service.files().get_media(fileId=file_id)
    buf = io.BytesIO()
    dl = MediaIoBaseDownload(buf, req)
    done = False
    while not done:
        _, done = dl.next_chunk()
    buf.seek(0)
    return buf.read()


# ── CACHÉ DE ENCODINGS ───────────────────────────────────────────────────
def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)
    return {}


def save_cache(cache: dict):
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(cache, f)


def process_photo(photo: dict, cache_existing: dict, force: bool) -> dict:
    """Procesa una foto: descarga, extrae encoding. Cada worker tiene su propio service."""
    fid = photo["id"]
    if fid in cache_existing and not force:
        return {"fid": fid, "status": "skipped", "metadata": photo, "encodings": cache_existing[fid]["encodings"]}
    try:
        service   = get_drive_service()   # conexión propia por thread
        img_bytes = download_photo_bytes(service, fid)
        img_rgb   = bytes_to_rgb(img_bytes, photo["name"])
        with _face_lock:
            faces = _face_app.get(img_rgb)
        encodings = [f.embedding for f in faces]
        print(f"  ✓ {photo['name']} — {len(encodings)} rostro(s)")
        return {"fid": fid, "status": "ok", "metadata": photo, "encodings": encodings}
    except Exception as e:
        print(f"  ✗ {photo['name']}: {e}")
        return {"fid": fid, "status": "error", "metadata": photo, "encodings": []}


_build_progress = {"running": False, "total": 0, "done": 0, "processed": 0, "skipped": 0, "errors": 0}
_build_lock = threading.Lock()


def build_cache(force: bool = False):
    """Descarga y procesa fotos en paralelo con ThreadPoolExecutor."""
    global _build_progress
    cache          = {} if force else load_cache()
    cache_lock     = threading.Lock()
    photos         = list_drive_photos()

    with _build_lock:
        _build_progress = {"running": True, "total": len(photos), "done": 0, "processed": 0, "skipped": 0, "errors": 0}

    print(f"  Iniciando con {WORKERS} workers paralelos...")

    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futures = {ex.submit(process_photo, p, cache, force): p for p in photos}
            save_counter = 0
            for future in as_completed(futures):
                result = future.result()
                with cache_lock:
                    cache[result["fid"]] = {
                        "metadata":  result["metadata"],
                        "encodings": result["encodings"],
                    }
                    save_counter += 1
                    with _build_lock:
                        _build_progress["done"] += 1
                        if result["status"] == "ok":
                            _build_progress["processed"] += 1
                        elif result["status"] == "skipped":
                            _build_progress["skipped"] += 1
                        else:
                            _build_progress["errors"] += 1

                    if save_counter % SAVE_EVERY == 0:
                        save_cache(cache)
                        print(f"  Guardado parcial ({save_counter}/{len(photos)})")

        save_cache(cache)
    finally:
        with _build_lock:
            _build_progress["running"] = False


# ── ENDPOINTS ────────────────────────────────────────────────────────────
@app.route("/api/search-face", methods=["POST"])
def search_face():
    if "photo" not in request.files:
        return jsonify({"error": "No se recibió ninguna imagen."}), 400

    file = request.files["photo"]
    if not file.filename:
        return jsonify({"error": "Archivo vacío."}), 400

    # Leer imagen subida
    try:
        img_bytes = file.read()
        img_rgb   = bytes_to_rgb(img_bytes, file.filename)
    except Exception:
        return jsonify({"error": "Formato de imagen no válido."}), 400

    # Detectar rostro en la foto subida
    with _face_lock:
        query_faces = _face_app.get(img_rgb)
    if not query_faces:
        return jsonify({"error": "No se detectó ningún rostro. Usá una foto clara de frente con buena iluminación."}), 422

    # Usar el rostro con mayor score de detección
    query_enc  = max(query_faces, key=lambda f: f.det_score).embedding
    query_norm = query_enc / (np.linalg.norm(query_enc) + 1e-6)

    # Cargar caché
    cache = load_cache()
    if not cache:
        return jsonify({"error": "El catálogo aún no está indexado. Pedile al administrador que ejecute /api/build-cache."}), 503

    # Comparar usando similitud coseno (InsightFace usa embeddings 512-d ArcFace)
    matches = []
    for fid, data in cache.items():
        encodings = data.get("encodings", [])
        if not encodings:
            continue
        best_sim = -1.0
        for enc in encodings:
            enc_norm = enc / (np.linalg.norm(enc) + 1e-6)
            sim = float(np.dot(query_norm, enc_norm))
            if sim > best_sim:
                best_sim = sim
        if best_sim >= TOLERANCE:
            conf = round(best_sim * 100, 1)
            meta = data["metadata"]
            matches.append({
                "id":         fid,
                "name":       meta.get("name", "Sin nombre"),
                "thumbnail":  meta.get("thumbnailLink", ""),
                "viewLink":   meta.get("webViewLink", ""),
                "confidence": conf,
            })

    matches.sort(key=lambda x: x["confidence"], reverse=True)
    return jsonify({"total": len(matches), "results": matches})


@app.route("/api/build-cache", methods=["POST"])
def build_cache_endpoint():
    """Inicia la construcción del caché en background. Protegido por X-Admin-Secret."""
    if request.headers.get("X-Admin-Secret", "") != ADMIN_SECRET:
        return jsonify({"error": "No autorizado."}), 401
    if not DRIVE_FOLDER_ID:
        return jsonify({"error": "DRIVE_FOLDER_ID no configurado."}), 500
    with _build_lock:
        if _build_progress["running"]:
            return jsonify({"error": "Ya hay un proceso corriendo.", **_build_progress}), 409
    force = request.args.get("force", "false").lower() == "true"
    threading.Thread(target=build_cache, args=(force,), daemon=True).start()
    return jsonify({"message": "Proceso iniciado. Consultá /api/build-progress para ver el avance."})


@app.route("/api/build-progress", methods=["GET"])
def build_progress():
    with _build_lock:
        progress = dict(_build_progress)
    pct = round(progress["done"] / progress["total"] * 100, 1) if progress["total"] else 0
    return jsonify({**progress, "percent": pct})


@app.route("/api/status", methods=["GET"])
def status():
    cache = load_cache()
    total_faces = sum(len(v.get("encodings", [])) for v in cache.values())
    return jsonify({
        "cached_photos": len(cache),
        "total_faces_indexed": total_faces,
        "drive_folder_configured": bool(DRIVE_FOLDER_ID),
        "tolerance": TOLERANCE,
    })


if __name__ == "__main__":
    if not DRIVE_FOLDER_ID:
        print("⚠  DRIVE_FOLDER_ID no configurado. Configura el archivo .env antes de usar.")
    app.run(debug=False, use_reloader=False, host="0.0.0.0", port=5050)
