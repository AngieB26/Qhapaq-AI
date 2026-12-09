# Reporte del producto · Qhapaq AI

**Integrantes:** [COMPLETAR]
**Producto:** se ejecuta en local, ver README (`python app/generar_pronostico.py` y abrir `app/index.html`)
**Video pitch:** [COMPLETAR link]

---

## 1. ¿Qué modelo o arquitectura usaron?

Ensamble de **9 U-Nets** (3 configuraciones de rezagos del GFS × 3 semillas, ancho 64), promediadas y mezcladas con una **regresión ridge sobre PCA** (K=300, λ=4000, 5 rezagos: ±4, ±2, 0 h, entrenada con los últimos 75 días).

- **Entradas de la U-Net:** ventana de GFS normalizada (grilla gruesa 17×13), remuestreada a 3 km, más rasgos de relieve (DEM) y un mapa estático aprendido.
- **Salida:** anomalía normalizada respecto a la climatología horaria; predicción = climatología[hora] + salida × desviación.
- **Mezcla:** pesos de la U-Net por variable, [RH, T, U, V] = [0.4, 0.5, 0.6, 0.7] (el resto es ridge). La humedad se recorta a 0–100 %.
- **Validación:** corte temporal (últimas semanas de junio de 2024), nunca split aleatorio.

| | |
|---|---|
| Arquitectura | Ensamble de 9 U-Nets + ridge/PCA |
| Parámetros / tamaño de los pesos | ~89 MB (`models/modelo_v12.pt`) |
| Score en el leaderboard público | [COMPLETAR con el score de la submission V12] |
| Score en tu validación local | [COMPLETAR] |
| Tiempo de inferencia | ~100 s para 792 horas en CPU (≈ 0.13 s por hora); [COMPLETAR hardware] |

## 2. ¿Para quién es y qué problema le resuelve?

**Agricultores y productores de la Cordillera Blanca** (Caraz, Yungay, Carhuaz, Huaraz, Recuay, Catac). La decisión: **proteger o no los cultivos de la helada esta noche** (regar al atardecer, cubrir con plástico o paja, postergar siembra o trasplante). Hoy deciden con el pronóstico general de la ciudad, que no distingue la altitud de su chacra, donde la diferencia puede ser de varios grados. Con el producto ven el riesgo para su altitud y su cultivo, la hora y qué hacer.

## 3. ¿Cuál es la propuesta de valor del producto?

Responder en una pantalla y en lenguaje simple «¿hielo esta noche en mi chacra?», con la hora y qué hacer, en vez de obligar al agricultor a interpretar mapas o tablas. Evita pérdidas por una helada no prevista y labores innecesarias cuando no la hay.

## 4. ¿Por qué tu producto es diferente a algo usual?

- **Decisión, no mapa:** el centro del producto es la alerta de helada de «Mi chacra», no el pronóstico general.
- **A medida de la chacra:** corrige por la altitud de la chacra del usuario y usa un umbral según la sensibilidad del cultivo (alta: hortalizas, habas, maíz tierno; media: papa, maíz; baja: cebada, quinua).
- **Accionable:** da sugerencias de protección, la mejor ventana para fumigar y un aviso listo para copiar o enviar por WhatsApp a la comunidad.
- **Lenguaje del usuario:** frases sin términos técnicos y una frase en quechua (marcada «por validar» con hablantes de Áncash).

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. `app/gfs_forecast.py` descarga el GFS de Open-Meteo (con caché).
2. `app/qhapaq_modelo.py` carga `models/modelo_v12.pt`, los mismos pesos de la submission de Kaggle, y genera RH, T, U, V a 3 km por hora.
3. `app/generar_pronostico.py` recorta 7 días desde las 00:00 de hoy en Lima y guarda `pronostico.js`.
4. La página lee ese archivo:
   - **Mapa:** muestra las grillas sobre el relieve real.
   - **Mi chacra:** interpola la temperatura en la ubicación de la zona del agricultor y la corrige por la diferencia entre la altitud de su chacra y la del terreno del modelo (6.5 K/km). Con eso calcula la mínima nocturna (18:00–09:00), compara con el umbral del cultivo y arma el semáforo y el aviso.
   - El viento (U, V) define la ventana de fumigación.
- El análisis de texto es **por reglas**; no usa un LLM.

## 6. Limitaciones y próximos pasos

- **Mínima en la planta:** el producto estima la temperatura del **aire**; la helada sobre la planta suele ser más fría. Los umbrales por cultivo son referenciales y falta validarlos con un agrónomo o SENAMHI.
- **Altitud:** la corrección es una tasa fija (6.5 K/km); no modela inversiones térmicas ni cold pooling en valles.
- **Sin validación de campo:** no se ha comparado con estaciones ni con heladas observadas. Tampoco se midió aún el error del modelo solo en horas nocturnas frente al GFS con corrección de altitud.
- **Dependencia del GFS:** si Open-Meteo falla, se usa el último pronóstico guardado y la página avisa.
- **Quechua:** frase por validar con hablantes locales.
- **Próximos pasos:** registro «¿Heló anoche?» del agricultor para calibrar su umbral, validar con estaciones, avisos automáticos por WhatsApp o SMS, y mapa de mínimas nocturnas.
