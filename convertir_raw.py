"""
321 Legendary — Conversor RAW → JPG optimizado
Uso: python3 convertir_raw.py --input /carpeta_principal --output /ruta/fotos_jpg

Opciones:
  --input    Carpeta raíz (busca RAW en todas las subcarpetas)
  --output   Carpeta destino para los JPG (se crea si no existe)
  --size     Lado máximo en px (default: 1600)
  --quality  Calidad JPEG 1-95 (default: 82)
  --workers  Hilos paralelos (default: 4)
"""

import sys
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import rawpy
from PIL import Image

RAW_EXTENSIONS = {".arw", ".cr2", ".cr3", ".nef", ".orf", ".raf", ".dng", ".rw2", ".raw"}


def convert_file(raw_path: Path, out_dir: Path, max_size: int, quality: int) -> tuple:
    """Convierte un archivo RAW a JPG. Retorna (nombre, ok, mensaje)."""
    # Preserva subcarpeta en el nombre para evitar colisiones entre carpetas
    # Ej: evento1/foto.ARW → evento1__foto.jpg
    rel = raw_path.parent.name
    safe_name = f"{rel}__{raw_path.stem}.jpg" if rel else f"{raw_path.stem}.jpg"
    out_path = out_dir / safe_name

    if out_path.exists():
        return (raw_path.name, True, "omitido")

    try:
        with rawpy.imread(str(raw_path)) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                half_size=False,
                no_auto_bright=False,
                output_bps=8,
            )

        img = Image.fromarray(rgb)

        w, h = img.size
        if max(w, h) > max_size:
            ratio = max_size / max(w, h)
            img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

        img.save(str(out_path), "JPEG", quality=quality, optimize=True)
        size_kb = out_path.stat().st_size // 1024
        return (raw_path.name, True, f"{size_kb} KB")

    except Exception as e:
        return (raw_path.name, False, f"ERROR: {e}")


def main():
    parser = argparse.ArgumentParser(description="Convierte RAW → JPG (recursivo)")
    parser.add_argument("--input",   required=True, help="Carpeta raíz con los RAW")
    parser.add_argument("--output",  required=True, help="Carpeta destino JPG")
    parser.add_argument("--size",    type=int, default=1600, help="Lado máximo en px (default: 1600)")
    parser.add_argument("--quality", type=int, default=82,   help="Calidad JPEG (default: 82)")
    parser.add_argument("--workers", type=int, default=4,    help="Hilos paralelos (default: 4)")
    args = parser.parse_args()

    in_dir  = Path(args.input)
    out_dir = Path(args.output)

    if not in_dir.exists():
        print(f"\nError: la carpeta no existe: {in_dir}")
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Búsqueda RECURSIVA en todas las subcarpetas
    files = [f for f in in_dir.rglob("*") if f.suffix.lower() in RAW_EXTENSIONS]

    if not files:
        print(f"\nNo se encontraron archivos RAW en {in_dir} ni sus subcarpetas.")
        sys.exit(0)

    # Resumen de carpetas encontradas
    carpetas = sorted({f.parent.relative_to(in_dir) for f in files})

    print(f"\n321 Legendary — Conversor RAW → JPG")
    print(f"{'─'*50}")
    print(f"  Entrada   : {in_dir}")
    print(f"  Salida    : {out_dir}")
    print(f"  RAW total : {len(files)} archivos en {len(carpetas)} carpeta(s)")
    print(f"  Tamaño    : máx {args.size}px  |  calidad {args.quality}")
    print(f"  Workers   : {args.workers}")
    print(f"{'─'*50}")
    print(f"  Carpetas detectadas:")
    for c in carpetas:
        count = sum(1 for f in files if f.parent.relative_to(in_dir) == c)
        print(f"    {'.' if str(c) == '.' else c}/  ({count} fotos)")
    print(f"{'─'*50}\n")

    start   = time.time()
    ok      = 0
    errors  = 0
    skipped = 0

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(convert_file, f, out_dir, args.size, args.quality): f for f in files}
        for i, future in enumerate(as_completed(futures), 1):
            name, success, msg = future.result()
            if msg == "omitido":
                skipped += 1
            elif success:
                ok += 1
            else:
                errors += 1

            pct     = int((i / len(files)) * 32)
            bar     = "█" * pct + "░" * (32 - pct)
            elapsed = time.time() - start
            eta     = (elapsed / i) * (len(files) - i) if i > 0 else 0
            mins    = int(eta // 60)
            secs    = int(eta % 60)
            eta_str = f"{mins}m {secs}s" if mins else f"{secs}s"
            status  = "✓" if success else "✗"
            print(f"\r  [{bar}] {i}/{len(files)}  ETA {eta_str}  {status} {name}", end="", flush=True)

    elapsed  = time.time() - start
    total_mb = sum(f.stat().st_size for f in out_dir.glob("*.jpg")) / (1024 * 1024)
    mins     = int(elapsed // 60)
    secs     = int(elapsed % 60)

    print(f"\n\n{'─'*50}")
    print(f"  Completado en {mins}m {secs}s")
    print(f"  ✓ Convertidos  : {ok}")
    print(f"  → Omitidos     : {skipped}  (ya existían)")
    print(f"  ✗ Errores      : {errors}")
    print(f"  Tamaño total   : {total_mb:.0f} MB")
    print(f"{'─'*50}")
    print(f"\n  Próximo paso:")
    print(f"  1. Sube la carpeta '{out_dir.name}/' a Google Drive")
    print(f"  2. Actualiza DRIVE_FOLDER_ID en backend/.env")
    print(f"  3. Corre: curl -X POST http://localhost:5050/api/build-cache?force=true \\")
    print(f"              -H 'X-Admin-Secret: changeme321'\n")


if __name__ == "__main__":
    main()
