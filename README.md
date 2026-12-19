# OE2: auditoría de SpaPhish v5 y pipeline de características

Código del Capítulo 8 del proyecto de título (clasificador de correos de phishing).
Ejecutado con Python 3.13 (Linux) y Python 3.12 (Windows 11).

## Datos
SpaPhish v5, Mendeley Data, DOI 10.17632/hz2d6gz7pc.5 (CC BY 4.0). El CSV no se incluye.
SHA-256 esperado: `656b2245d58da72d640680e5c2a168673a130b38607f2a427c773bbb167e995e`.
El README del corpus indica separador `;`, pero el archivo v5 usa `,` con BOM UTF-8.

## Pasos en Linux
```
pip install -r requirements.txt
python src/auditar.py <ruta_csv> salidas        # auditoría, grupos y manifiestos (semilla 42)
python src/humo.py <ruta_csv> salidas           # prueba de humo, sólo desarrollo
SPAPHISH_CSV=<ruta_csv> python -m pytest -v tests
```

## Pasos en Windows (PowerShell, desde esta carpeta)
```powershell
py -3.12 -m venv "$HOME\venv-oe2"
$py = "$HOME\venv-oe2\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:SPAPHISH_CSV = "<ruta_csv>"
mkdir salidas_windows
& $py -m pytest -v tests
& $py src\auditar.py $env:SPAPHISH_CSV salidas_windows
& $py src\humo.py $env:SPAPHISH_CSV salidas_windows
```

## Salidas
- `salidas/`: ejecución original del 07/12/2026 (Linux).
- `salidas_windows/`: reproducción del 18/12/2026 (Windows 11, Python 3.12.3). Los hash de los
  manifiestos difieren porque Windows escribe saltos de línea CRLF; la partición es la misma.

## Regla
`salidas/manifiesto_prueba_SELLADO.csv` sólo identifica los correos de prueba. Ningún script de este
directorio entrena ni evalúa con ellos; la prueba se abre una sola vez en el OE3, con el modelo ya elegido.
