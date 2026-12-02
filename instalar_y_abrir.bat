@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === Detección de grietas en concreto ===
if not exist .venv (
  echo Creando el entorno virtual .venv ...
  python -m venv .venv
)
call .venv\Scripts\activate.bat
echo Instalando librerías (solo tarda la primera vez)...
python -m pip install -q -r requirements.txt
echo.
echo Abriendo la página en el navegador. Para detenerla cierra esta ventana.
streamlit run main.py
pause
