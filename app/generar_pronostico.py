"""Qhapaq AI · genera pronostico.js para la página.

    GFS actual (Open-Meteo)  ->  modelo Qhapaq AI v12 (U-Net + ridge)  ->  app/pronostico.js

Uso (necesita internet para Open-Meteo):
    python app/generar_pronostico.py                      # descarga el GFS de ahora y lo pasa por el modelo
    python app/generar_pronostico.py --ejemplo test.npz   # SOLO para probar sin internet: usa el GFS del test de Kaggle

Si Open-Meteo falla, usa la última descarga guardada (gfs_cache.npz) y lo avisa en pantalla.
Pesos: models/modelo_v12.pt (los mismos de la submission final en Kaggle).
"""
import argparse, base64, json, os, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

APP = Path(__file__).resolve().parent
RAIZ = APP.parent
sys.path.insert(0, str(APP))
from qhapaq_modelo import QhapaqModelo
from gfs_forecast import get_gfs_forecast

DIAS = 7
PASADAS, FUTURAS = 48, 8 * 24 // 1          # horas pasadas (para empezar a las 00:00 de Lima) y colchón del modelo


def b64(a, escala):
    return base64.b64encode(np.round(a * escala).astype('<i2').tobytes()).decode()


def descargar(cache):
    """GFS actual; si falla Open-Meteo, usa la última descarga guardada."""
    try:
        X, t = get_gfs_forecast(forecast_hours=DIAS * 24 + 24, past_hours=PASADAS, cache_path=str(cache), cache_max_age_h=1.0)
        return X, t, 'GFS Open-Meteo', None
    except Exception as e:
        if cache.exists():
            d = np.load(cache)
            print('AVISO: Open-Meteo falló (%s). Se usa la última descarga guardada.' % e)
            return d['X'], d['times'], 'GFS Open-Meteo (caché)', datetime.fromtimestamp(cache.stat().st_mtime, timezone.utc)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ejemplo', help='npz del test de Kaggle (solo para pruebas sin internet)')
    ap.add_argument('--pesos', default=str(RAIZ / 'models' / 'modelo_v12.pt'))
    ap.add_argument('--salida', default=str(APP / 'pronostico.js'))
    a = ap.parse_args()

    if a.ejemplo:
        z = np.load(a.ejemplo); X, t = z['X'], z['times']; fuente = 'Ejemplo (GFS del test de Kaggle, 2024)'; guardado = None
    else:
        X, t, fuente, guardado = descargar(RAIZ / 'gfs_cache.npz')

    m = QhapaqModelo(a.pesos)
    t0 = time.time(); P, _, _ = m.predecir(X, t); print('modelo: %.0f s para %d horas' % (time.time() - t0, len(t)))

    # recorte: 7 días de Lima empezando a las 00:00 (= 05 UTC)
    utc = [datetime.strptime(s, '%Y%m%d%H') for s in t]
    if a.ejemplo:
        ini = next(i for i, d in enumerate(utc) if d.hour == 5)
    else:  # arranca en las 00:00 de HOY en Lima; si no hay, en el primer día completo disponible
        hoy = (datetime.now(timezone.utc) - timedelta(hours=5)).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None) + timedelta(hours=5)
        ini = next((i for i, d in enumerate(utc) if d == hoy), None)
        if ini is None:
            ini = next(i for i, d in enumerate(utc) if d.hour == 5)
    sel = slice(ini, min(len(t), ini + DIAS * 24))
    P, tt = P[sel], list(t[sel])
    lat0 = m.ck['wrf_lats'].float().numpy(); lon0 = m.ck['wrf_lons'].float().numpy(); dem = m.ck['dem'].float().numpy()

    js = {'fuente': fuente, 'ejemplo': bool(a.ejemplo), 'generado_utc': datetime.now(timezone.utc).strftime('%Y%m%d%H%M'),
          'gfs_guardado_utc': guardado.strftime('%Y%m%d%H%M') if guardado else None,
          'times': tt, 'rows': 70, 'cols': 35, 'lats': [round(float(v), 4) for v in lat0], 'lons': [round(float(v), 4) for v in lon0],
          'dem': b64(dem, 1),
          'RH': b64(P[..., 0], 100), 'T': b64(P[..., 1] - 273.15, 100), 'U': b64(P[..., 2], 100), 'V': b64(P[..., 3], 100)}
    Path(a.salida).write_text('window.PRONOSTICO=' + json.dumps(js) + ';', encoding='utf-8')
    print('listo:', a.salida, '(%.1f MB)' % (os.path.getsize(a.salida) / 1e6), '| %d horas, desde %s UTC' % (len(tt), tt[0]))


if __name__ == '__main__':
    main()
