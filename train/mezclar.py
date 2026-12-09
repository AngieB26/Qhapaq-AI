"""Mezcla de las dos submissions: 0.6 x V12 + 0.4 x V11 (score público 0.49485).

Uso (desde la raíz del repo):
    python train/mezclar.py submission_v12.csv submission_v11.csv submission_mezcla.csv

submission_v12.csv  = submission.csv que genera train/submission_notebook.ipynb
submission_v11.csv  = submission.csv que genera train/v11_notebook.ipynb
"""
import sys
import pandas as pd

W_V12, W_V11 = 0.6, 0.4
VARS = ['RH', 'T', 'U', 'V']

a_path, b_path, out_path = sys.argv[1:4]
a, b = pd.read_csv(a_path), pd.read_csv(b_path)
assert (a['id'] == b['id']).all(), 'Los dos archivos deben tener los mismos ids en el mismo orden'

out = a[['id']].copy()
for v in VARS:
    out[v] = (W_V12 * a[v] + W_V11 * b[v]).round(3)
out['RH'] = out['RH'].clip(0, 100)       # la humedad relativa solo puede estar entre 0 y 100 %
out.to_csv(out_path, index=False)
print('listo:', out_path, out.shape)
