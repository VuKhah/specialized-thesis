@echo off
rem Bam dup de mo demo khi trinh bay: khong can mang sau khi trang da tai (tap dung san doc tu dia).
rem Khoa Gemini: dan vao tep gemini.local.env o goc repo (da gitignore).
cd /d "%~dp0\.."
set HF_HUB_OFFLINE=1
set PYTHONIOENCODING=utf-8
set GRADIO_ANALYTICS_ENABLED=False
python -m src.demo.app --open
pause
