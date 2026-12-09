# imgtotext

Turn a photo or video into animated ASCII art.

- `index.html` – browser version (open it, or host it anywhere). Draw-in intro, colour toggle, upload your own photo/video. No server needed.
- `ascii_eyes.py` – desktop version (pygame + OpenCV): `pip install pygame opencv-python numpy`, put a video next to it as `eyes.mp4`, run `python ascii_eyes.py`.
- `prep_photo.py` – crops/tones a portrait before embedding it in `index.html`.
