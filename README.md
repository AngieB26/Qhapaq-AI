# Qhapaq AI · Alerta de heladas para agricultores de la Cordillera Blanca

**Hackathon IA PUCP 2026** · DSC PUCP × IA-PUCP

Qhapaq AI convierte el pronóstico global GFS (~27 km) en mapas de 3 km de temperatura, humedad y viento para la Cordillera Blanca (Áncash), y lo usa para responder una sola pregunta del agricultor: **¿debo proteger mis cultivos de la helada esta noche?**

- **Video pitch:** [Qhapaq AI Pitch](https://www.youtube.com/watch?v=L1i3VeeIlww)
- **Integrantes:** Jair Alonso Mauricio Pezo, Edgar Adrián Ramírez Chávez, Marycielo Helen Bravo Ochante, Angelina Sharely Barrientos Quispe
- **Reporte:** [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md)

## Qué hace el producto

- **Mi chacra:** el agricultor elige su zona, la altitud de su chacra y la sensibilidad de su cultivo. Recibe un semáforo (Bajo, Moderado, Alto), la hora aproximada de la helada, las horas de frío, sugerencias de protección y la mejor ventana para fumigar (viento ≤ 15 km/h).
- **Aviso para la comunidad:** texto listo para copiar o enviar por WhatsApp, con una frase en quechua marcada como «por validar».
- **Mapa:** temperatura, humedad y viento a 3 km, con línea de tiempo por hora (hora de Lima, UTC−5) y 7 días.
- **Pronósticos, análisis y alertas:** gráficos por localidad y un análisis de texto basado en reglas (no usa un LLM).

## Cómo instalarlo y ejecutarlo

```bash
git clone https://github.com/AngieB26/Qhapaq-AI.git
cd Qhapaq-AI
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app/generar_pronostico.py
```

Luego abre `app/index.html` en el navegador.

`generar_pronostico.py`:
1. Descarga el GFS de Open-Meteo (sin API key) con `app/gfs_forecast.py`.
2. Corre el modelo con los pesos de `models/modelo_v12.pt` (unos 2 minutos en CPU).
3. Escribe `app/pronostico.js`, que lee la página.

Si no hay internet, usa el último GFS guardado (`gfs_cache.npz`) y la página lo avisa («Guardado hace X h»). Para probar sin internet: `python app/generar_pronostico.py --ejemplo data/test.npz`; la página muestra «Datos de ejemplo».

Refresca cada 1 a 6 horas; cada descarga cuenta ~221 llamadas del plan gratis de Open-Meteo.

## Modelo

Es **el mismo modelo** de la submission final de Kaggle: un ensamble de 9 U-Nets (3 configuraciones de rezagos × 3 semillas) mezclado con una regresión ridge sobre PCA. Detalles en el reporte. Los pesos están en `models/modelo_v12.pt` (~89 MB).

## Submissions finales de Kaggle

| Final | Cómo se reproduce | Score público |
|---|---|---|
| 1 · V12 | Correr `train/submission_notebook.ipynb` (genera `submission.csv` y `models/modelo_v12.pt`) | 0.49458 |
| 2 · Mezcla | Correr también `train/v11_notebook.ipynb`; guardar cada `submission.csv` con otro nombre (`submission_v12.csv`, `submission_v11.csv`) y luego `python train/mezclar.py submission_v12.csv submission_v11.csv submission_mezcla.csv` | 0.49485 |

Ambos notebooks usan solo la data oficial, con semillas fijas, y corren en Kaggle con GPU T4. **El producto usa los pesos del V12**, que es la parte principal (60 %) de la mezcla.

## Estructura

```text
├── REPORTE_PRODUCTO.md
├── requirements.txt
├── train/submission_notebook.ipynb   ← V12: entrena y genera el submission.csv final 1 (0.49458)
├── train/v11_notebook.ipynb          ← V11 (0.49174), usado solo en la mezcla del final 2
├── train/mezclar.py                  ← 0.6 × V12 + 0.4 × V11 = final 2 (0.49485)
├── models/modelo_v12.pt              ← pesos del modelo final
└── app/
    ├── index.html                    ← la plataforma
    ├── generar_pronostico.py         ← GFS → modelo → pronostico.js
    ├── qhapaq_modelo.py              ← carga los pesos y predice
    ├── gfs_forecast.py               ← descarga GFS de Open-Meteo (oficial)
    └── pronostico.js                 ← salida del modelo que lee la página
```

## Reglas de datos

`gfs_forecast.py` se usa solo en el producto. Para entrenar y para la submission de Kaggle se usó únicamente la data oficial de la competencia. No hay claves de API en el código.

## Referencia

Carhuancho, C., et al. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
