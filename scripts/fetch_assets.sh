#!/usr/bin/env bash
# Downloads the Vosk German model (needed to run compare.py) and the piper
# German voice (only needed to regenerate samples/). Large files, kept out of git.
set -e
UA="Mozilla/5.0"
mkdir -p models tts
if [ ! -d models/vosk-model-small-de-0.15 ]; then
  echo "Fetching Vosk German model (~45MB)..."
  curl -sL -A "$UA" -o models/de.zip https://alphacephei.com/vosk/models/vosk-model-small-de-0.15.zip
  python3 -c "import zipfile;zipfile.ZipFile('models/de.zip').extractall('models')"
  rm models/de.zip
fi
if [ ! -f tts/de_DE-thorsten-medium.onnx ]; then
  echo "Fetching piper German voice (~60MB, optional)..."
  B=https://huggingface.co/rhasspy/piper-voices/resolve/main/de/de_DE/thorsten/medium
  curl -sL -A "$UA" -o tts/de_DE-thorsten-medium.onnx "$B/de_DE-thorsten-medium.onnx"
  curl -sL -A "$UA" -o tts/de_DE-thorsten-medium.onnx.json "$B/de_DE-thorsten-medium.onnx.json"
fi
echo "Done."
