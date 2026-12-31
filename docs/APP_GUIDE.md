# App guide

Three ways to use the detector. All of them work with the models in this repo, without a GPU and without the training data. The browser page is also [online](https://srikar1209.github.io/xray-threat-detection/). Start each one from the repo root:

```bash
python -m pip install -r ui/requirements.txt

python ui/app.py                          # the app       http://127.0.0.1:7860
uvicorn ui.api:app --port 8000            # the API       http://127.0.0.1:8000/docs
python -m http.server 9000 -d ui/web      # browser page  http://127.0.0.1:9000
```

## Which one?

| | Model | Runs | Good for |
|---|---|---|---|
| **App** | big (YOLO11s) | on your computer, in Python | trying it with your own pictures |
| **API** | big (YOLO11s) | on a server, or in Docker | using it from other programs |
| **Browser page** | small (YOLO11n) | inside the browser, no server | showing it to someone. The picture stays on their device |

## What you get

| Answer | Meaning |
|---|---|
| **Clear** | no threat found |
| **Review** | not sure, a person should look |
| **Alarm** | very likely a threat |

- **Threats:** gun, bullet, knife, scissors, wrench, pliers, hammer, screwdriver, baton, handcuffs, dart, firework, sprayer, lighter.
- **Items to declare** are marked in blue and never stop a bag: power bank, liquid, laptop, phone, tablet, cosmetic.
- The percent next to an item is calibrated: 70% means right about 70% of the time.
- If the picture looks like no scanner that the model knows, you get a warning.

## API

| Call | What you give | What you get |
|---|---|---|
| `POST /predict` | a picture (up to 10 MB) | the answer, every item with box, percent and outline, and a bag `id` |
| `POST /feedback` | the bag `id` and what was really inside (`threat` or `clean`) | saved to `logs/feedback.jsonl` for the next training |
| `GET /stats` | nothing | how many bags were cleared, reviewed and stopped, speed, and a warning if many pictures come from an unknown scanner |
| `GET /health` | nothing | the item list and the two limits |

```bash
curl -F "file=@ui/web/examples/1_pidray.jpg" http://127.0.0.1:8000/predict
curl -X POST http://127.0.0.1:8000/feedback -H "Content-Type: application/json" -d '{"id": "ID_FROM_PREDICT", "truth": "clean"}'
```

Add `?outlines=false` to `/predict` if you don't need the outlines.

## Docker

```bash
docker build -t xray .
docker run -p 8000:8000 xray
```

The image holds only the API and its models, without PyTorch. Feedback is lost when the container is removed. To keep it, add `-v xray-logs:/srv/logs`.

## Good to know

- Use X-rays of whole bags, straight from a scanner. For other pictures the answer means nothing.
- It takes three looks at every bag, so one bag needs about 0.6 seconds on 2 CPU cores.
- This is a research demo. Do not use it for real screening.
