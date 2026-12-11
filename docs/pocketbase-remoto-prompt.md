Necesito configurar un servidor PocketBase (v0.23 o superior) que va a recibir
lecturas de patentes enviadas por uno o más lectores ALPR (Raspberry Pi con
cámaras Hikvision). Cada lector guarda primero en su propio PocketBase local y
después envía una copia a este servidor por la API REST, con reintentos si no
hay internet. Creá las colecciones, campos, índices y reglas de acceso que
siguen, y devolveme el JSON exportable de las colecciones (Settings > Export
collections) para poder versionarlo.

## 1. Colección de autenticación `readers` (tipo auth)
Usuarios que representan a cada lector (un usuario por equipo/predio).
- Campos extra:
  - `site` (text, requerido): identificador del predio, p. ej. "chocon".
  - `description` (text, opcional).
- Autenticación solo por email + contraseña; sin OAuth2 ni registro público.
- Reglas:
  - listRule / viewRule: `id = @request.auth.id`
  - createRule / updateRule / deleteRule: vacías = solo superusuarios.
- Crear un usuario de ejemplo: email `lector-chocon@<dominio>`, site "chocon"
  (la contraseña la defino yo; no la inventes ni la muestres).

## 2. Colección `plate_reads` (tipo base)
Una fila por lectura de patente de una cámara. Mismos campos que el lector
local, más los necesarios para recibir datos de varios lectores y con demora.

| campo        | tipo     | detalles |
|--------------|----------|----------|
| plate        | text     | requerido, max 10. Patente normalizada en mayúsculas sin espacios (AB123CD o ABC123; puede ser una lectura inválida). |
| confidence   | number   | 0 a 1. |
| valid        | bool     | true si cumple formato argentino (Mercosur LLDDDLL o viejo LLLDDD). |
| camera       | text     | max 50. Nombre de la cámara, p. ej. "cam-50", "cam-60". |
| event_type   | text     | max 50. Tipo de evento de la cámara, p. ej. "VMD". |
| photo        | file     | maxSelect 1, maxSize 5 MB, mimeTypes image/jpeg e image/png, thumbs "320x180". Opcional. |
| site         | text     | requerido, max 50. Predio de origen (igual al `site` del reader). |
| captured_at  | date     | requerido. Momento real de la lectura en el lector (puede ser bastante anterior a `created` si el lector estuvo sin internet). |
| source_id    | text     | requerido, max 50. ID del registro en el PocketBase local del lector; sirve para no duplicar en reintentos. |
| reader       | relation | a `readers`, maxSelect 1, requerido. |
| created      | autodate | onCreate. |
| updated      | autodate | onCreate + onUpdate. |

Índices:
- `CREATE UNIQUE INDEX idx_plate_reads_source ON plate_reads (site, source_id)`
- `CREATE INDEX idx_plate_reads_plate ON plate_reads (plate)`
- `CREATE INDEX idx_plate_reads_site_time ON plate_reads (site, captured_at)`
- `CREATE INDEX idx_plate_reads_camera ON plate_reads (camera)`

Reglas:
- createRule: `@request.auth.collectionName = "readers" && @request.body.reader = @request.auth.id && @request.body.site = @request.auth.site`
  (un lector solo puede crear registros a su nombre y de su predio).
- listRule / viewRule: vacías (solo superusuarios) por ahora; más adelante se
  abrirán a usuarios de consulta.
- updateRule / deleteRule: vacías (solo superusuarios). Los lectores nunca
  modifican ni borran.

## 3. Condiciones
- No crear hooks ni lógica extra todavía; solo colecciones, índices y reglas.
- Un POST repetido con el mismo (site, source_id) debe fallar por el índice
  único: el lector lo interpreta como "ya enviado".
- Más adelante se agregará una colección `passages` (una fila por paso de un
  vehículo, combinando las dos cámaras, con sentido entra/sale). No la crees
  ahora, pero no uses ese nombre para otra cosa.
- Al terminar, indicá cómo probar con curl: autenticarse como
  `lector-chocon` en `readers` y crear un registro de prueba con foto
  (multipart/form-data).
