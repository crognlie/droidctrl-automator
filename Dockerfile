FROM python:3.12-slim

RUN apt-get update && apt-get install -y \
    adb \
    ffmpeg \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir pytesseract Pillow numpy opencv-python-headless requests websocket-client cryptography

COPY automator.py gem.py backup.py player_dat.py /

CMD ["python", "-u", "/automator.py"]
