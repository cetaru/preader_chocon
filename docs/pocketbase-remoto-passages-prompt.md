En el servidor PocketBase (pb.tranky.ar) ya existen la colección auth `readers`
y la colección `plate_reads` (lecturas de patentes enviadas por lectores ALPR,
con índice único (site, source_id)). Necesito agregar lo siguiente, sin tocar
los datos existentes, y devolverme el JSON exportado de las colecciones.

## 1. Campos nuevos en `plate_reads`
| campo     | tipo   | detalles |
|-----------|--------|----------|
| height    | number | alto de la patente en píxeles en la foto guardada (más grande = más cerca). Opcional. |
| direction | text   | max 20. Sentido respecto de la cámara: "acerca", "aleja", "quieto" o vacío. Opcional. |

## 2. Colección nueva `passages` (tipo base)
Una fila por vehículo que cruza el portón, combinando las lecturas de las dos
cámaras. El lector la calcula y la envía una vez cerrada (nunca la modifica).

| campo       | tipo     | detalles |
|-------------|----------|----------|
| plate       | text     | requerido, max 10. Patente final votada entre todas las lecturas. |
| valid       | bool     | true si cumple formato argentino. |
| confidence  | number   | 0 a 1. |
| direction   | text     | max 20. "entra", "sale" o vacío si no se pudo determinar. |
| first_seen  | date     | requerido. Primera lectura del paso. |
| last_seen   | date     | requerido. Última lectura del paso. |
| cameras     | text     | max 100. Cámaras que lo vieron, en orden, p. ej. "cam-60,cam-50". |
| read_count  | number   | cantidad de lecturas combinadas. |
| read_ids    | json     | maxSize 20000. Lista de `source_id` de las lecturas en `plate_reads` (mismo site). |
| photo       | file     | maxSelect 1, maxSize 5 MB, image/jpeg e image/png, thumbs "320x180". Opcional. |
| site        | text     | requerido, max 50. |
| source_id   | text     | requerido, max 50. ID de la pasada en el lector. |
| reader      | relation | a `readers`, maxSelect 1, requerido. |
| created     | autodate | onCreate. |
| updated     | autodate | onCreate + onUpdate. |

Índices:
- `CREATE UNIQUE INDEX idx_passages_source ON passages (site, source_id)`
- `CREATE INDEX idx_passages_site_time ON passages (site, first_seen)`
- `CREATE INDEX idx_passages_plate ON passages (plate)`

Reglas (igual que `plate_reads`):
- createRule: `@request.auth.collectionName = "readers" && @request.body.reader = @request.auth.id && @request.body.site = @request.auth.site`
- listRule / viewRule / updateRule / deleteRule: vacías (solo superusuarios).

## 3. Condiciones
- Un POST repetido con el mismo (site, source_id) debe fallar por el índice
  único; el lector lo toma como "ya enviado".
- Sin hooks ni lógica extra todavía. Más adelante se agregarán un padrón de
  vehículos (propietarios, constructores, etc.) y resúmenes diarios.
- Al terminar, indicá cómo probar con curl: autenticarse como
  `lector-chocon@tranky.ar` en `readers` y crear una pasada de prueba.
