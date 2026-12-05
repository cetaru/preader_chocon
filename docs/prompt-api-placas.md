# Integración con el lector de patentes (plate_reader2)

Necesito que mi app consuma el endpoint de últimas patentes detectadas de un servicio
que corre en una Raspberry Pi. Es una API HTTP de solo lectura, sin autenticación.

## Conexión

- URL base: `http://192.168.0.29:8081` (desde la red local)
  o `http://10.8.0.3:8081` (desde la VPN).
- Solo funciona dentro de esa red. No está expuesto a internet.
- La IP de la Pi puede cambiar. Dejá la URL base como variable de configuración.

## Endpoint principal

`GET /plates/latest`

Parámetros opcionales:
- `limit`: cantidad de lecturas, por defecto 10, máximo 100. Si no es un número, responde 400.
- `valid`: por defecto devuelve solo lecturas con formato de patente argentina válido
  (Mercosur `AB123CD` o antiguo `ABC123`). Con `valid=all` incluye también las lecturas
  inválidas (OCR dudoso).

Las lecturas vienen de la más nueva a la más vieja.

### Ejemplo de respuesta

```json
{
  "count": 2,
  "plates": [
    {
      "id": "xpgvw5mm54ymj1b",
      "plate": "GOO137",
      "confidence": 0.94,
      "valid": true,
      "camera": "cam-60",
      "event_type": "VMD",
      "created": "2026-12-05 15:04:45.714Z",
      "photo_url": "http://192.168.0.29:8090/api/files/pbc_3887688916/xpgvw5mm54ymj1b/snapshot_owq21b5nfp.jpg"
    }
  ]
}
```

### Campos

| Campo | Significado |
|---|---|
| `id` | Identificador único del registro. Usalo para detectar lecturas nuevas. |
| `plate` | Patente en mayúsculas, sin espacios ni guiones. |
| `confidence` | Confianza del OCR, de 0 a 1. |
| `valid` | `true` si coincide con un formato argentino. |
| `camera` | `cam-50` es la ENTRADA y `cam-60` es la SALIDA. |
| `event_type` | Tipo de evento que disparó la captura (hoy `VMD`). |
| `created` | Fecha y hora en UTC, formato `YYYY-MM-DD HH:MM:SS.mmmZ`. La zona local es UTC-3. |
| `photo_url` | URL de la foto del vehículo, o `null` si la foto ya fue borrada. |

## Cómo consumirlo

- No es un stream. Hacé polling cada 10 a 30 segundos con `limit=10`.
- Guardá los `id` ya procesados y tratá como nuevas solo las lecturas con un `id` que no viste.
- Convertí `created` a hora local al mostrarlo. Tiene un espacio en lugar de `T`, así que
  normalizalo antes de parsearlo.
- Una misma patente puede aparecer más de una vez, por ejemplo al entrar y al salir. Eso es
  normal. Decidí en tu app si agrupás por `plate` y `camera`.
- Si querés usar solo lecturas confiables, filtrá además por `confidence` (por ejemplo ≥ 0.8).

## Fotos

- `photo_url` apunta al puerto 8090 (PocketBase) del mismo host al que te conectaste.
- Se pueden pedir con un GET normal. Devuelven un JPEG de 1920×1080, de unos 150–200 KB.
- Una limpieza automática borra las fotos más viejas cuando el disco se llena. Una foto
  que antes cargaba puede dar 404 después. Si necesitás conservarla, descargala al
  detectar la lectura.

## Errores

- `400` si `limit` no es un número.
- `502` con `{"error": "database unavailable"}` si la base de datos no responde.
  Reintentá en el siguiente ciclo, sin insistir en bucle.
- Un timeout o un error de conexión significa que el servicio está caído o reiniciando.
  Reintentá con espera creciente.
- El endpoint no limita la cantidad de consultas, pero cada una consulta la base de datos.
  No pidas con más frecuencia que cada 5 segundos.

## Otros endpoints útiles (mismo servidor, puerto 8081)

- `GET /cameras`: estado de las dos cámaras en JSON.
- `GET /cameras/cam-50/latest.jpg` y `GET /cameras/cam-60/latest.jpg`: última imagen de cada
  cámara (JPEG, se renueva cada 10 s).

## Cabeceras

- La respuesta incluye `Access-Control-Allow-Origin: *`, así que se puede llamar desde un
  navegador sin problemas de CORS.

## Seguridad

- No hay autenticación: cualquiera con acceso a la red ve las patentes y las fotos.
  No lo publiques a internet sin agregar una clave o un proxy con login.
