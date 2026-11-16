"""Start the prediction service with Waitress on Windows, Linux, or Docker."""

import os

from waitress import serve

from predict import DEFAULT_MODEL_PATH, create_app


def main():
    app = create_app(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    if not app.config["MODEL_READY"]:
        raise SystemExit("Model missing. Run python train.py before starting the service.")
    port = int(os.environ.get("PORT", "9696"))
    print(f"Serving purchase predictions on http://127.0.0.1:{port}", flush=True)
    serve(app, host="0.0.0.0", port=port, threads=4)


if __name__ == "__main__":
    main()
