# plate — Lector de patentes local (Hikvision + RPi4 + PocketBase)

Lee patentes de vehículos detectados por 2 cámaras Hikvision DS-2CD1023G2-I y
guarda cada lectura (patente, confianza, cámara, foto) en PocketBase. Todo corre
local en una Raspberry Pi 4 (2GB), sin cloud.

## Cómo funciona

1. La cámara detecta un vehículo (Motion Detection 2.0) y lo publica en su
   `alertStream` ISAPI. El servicio mantiene una conexión HTTP long-poll por cámara.
2. Ante un evento de vehículo, pide **un** snapshot JPEG a la cámara
   (`/ISAPI/Streaming/channels/101/picture`). No se procesa video continuo.
3. `fast-alpr` (ONNX, CPU) detecta y lee la patente. Se valida formato argentino
   (Mercosur `AB123CD` o viejo `ABC123`).
4. Se guarda en PocketBase (colección `plate_reads`) con la foto. Si PocketBase
   está caído, el registro se encola en disco y se reintenta cada 30s.

Además expone un mini servidor HTTP (sección `[web]` de config, puerto 8081)
con la última imagen de cada cámara, refrescada cada `snapshot_interval`
segundos (default 10) — pensado para consumir desde otras aplicaciones:

- `GET /cameras` — JSON con estado de todas las cámaras
- `GET /cameras/<nombre>/latest.jpg` — última imagen cacheada (ej: `/cameras/cam-60/latest.jpg`)

## Estructura

- `reader/` — servicio Python (`plate_reader`), config, script de setup de colección
- `pb/` — PocketBase (instancia dev, x86_64)
- `deploy/` — units systemd + `install.sh` para la Pi (requiere OS 64-bit / aarch64)

## Desarrollo local

```bash
cd reader
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
cp config.example.toml config.toml   # editar credenciales

# PocketBase dev
(cd ../pb && ./pocketbase serve)     # admin UI en http://127.0.0.1:8090/_/
./venv/bin/python setup_collection.py

# Probar con una imagen suelta
./venv/bin/python -m plate_reader --image foto.jpg [--save]

# Test end-to-end sin cámaras: simulador
./venv/bin/python tools/simulate_camera.py --image foto.jpg --port 8080 &
# en config.toml: host = "127.0.0.1:8080"
./venv/bin/python -m plate_reader
```

## Deploy en la Raspberry Pi

```bash
sudo bash deploy/install.sh   # ver pasos que imprime al final
```

Pasos clave post-install: crear superuser de PocketBase, editar
`/opt/plate/reader/config.toml` y los `Environment=` del unit, correr
`setup_collection.py`, y **antes de producción** correr
`python -m plate_reader --log-events` contra las cámaras reales para ver qué
`eventType`/`detectionTarget` emite el firmware y ajustar el filtro en config.

## Configuración de cámaras (Hikvision)

En la web UI de cada cámara: habilitar *Motion Detection* con *target
classification: vehicle* (Motion Detection 2.0), armar el área sobre la calzada,
y en *Linkage Method* activar *Notify Surveillance Center* (eso publica el evento
en el alertStream). Recomendado: shutter rápido (WDR/exposición) para que la
patente no salga movida de noche.
