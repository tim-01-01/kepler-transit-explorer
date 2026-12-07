import argparse
import asyncio
import json
import logging
from http import HTTPStatus
from math import isfinite

import joblib
from tornado.httpserver import HTTPServer
from tornado.web import Application, HTTPError, RequestHandler, StaticFileHandler

from src.comparison_runtime import (
    comparison_metadata,
    load_comparison,
    predict_comparison,
)
from src.data.curves import EXAMPLE_ROWS, load_example, parse_csv_curve
from src.data.preprocessing import N_MEASUREMENTS
from src.model import (
    MODEL_PATH,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    PROJECT_ROOT,
    THRESHOLD,
)

WEB_ROOT = PROJECT_ROOT / "src" / "web"
logger = logging.getLogger(__name__)


def parse_curve(body):
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError) as error:
        raise HTTPError(400, reason="Expected a valid JSON body.") from error

    if not isinstance(payload, dict) or set(payload) != {"flux"}:
        raise HTTPError(422, reason="Expected a JSON object with a flux field.")
    flux = payload["flux"]
    if not isinstance(flux, list) or len(flux) != N_MEASUREMENTS:
        raise HTTPError(422, reason=f"Expected exactly {N_MEASUREMENTS} measurements.")

    try:
        valid = all(type(value) in (int, float) and isfinite(value) for value in flux)
    except OverflowError:
        valid = False
    if not valid:
        raise HTTPError(422, reason="All measurements must be finite numbers.")
    return flux


def read_prediction_flux(request):
    content_type = request.headers.get("Content-Type", "").partition(";")[0]
    if content_type.strip().lower() != "application/json":
        raise HTTPError(415, reason="Use Content-Type: application/json.")
    return parse_curve(request.body)


class HealthHandler(RequestHandler):
    def get(self):
        self.write({"status": "ok"})


class JsonHandler(RequestHandler):
    def write_error(self, status_code, **kwargs):
        error = kwargs["exc_info"][1] if "exc_info" in kwargs else None
        reason = error.reason if isinstance(error, HTTPError) else None
        self.finish({"error": reason or HTTPStatus(status_code).phrase})


class ExampleHandler(JsonHandler):
    def get(self, name):
        if name not in EXAMPLE_ROWS:
            raise HTTPError(404, reason="Training example not found.")
        try:
            self.write(load_example(name))
        except (OSError, ValueError) as error:
            raise HTTPError(503, reason="Training examples are unavailable.") from error


class CsvHandler(JsonHandler):
    def post(self):
        try:
            self.write({"flux": parse_csv_curve(self.request.body)})
        except ValueError as error:
            self.set_status(422)
            self.finish({"error": str(error)})


class PredictionHandler(JsonHandler):
    def initialize(self, model):
        self.model = model

    def post(self):
        flux = read_prediction_flux(self.request)
        score = float(self.model.predict_proba([flux])[0, 1])
        label = POSITIVE_LABEL if score >= THRESHOLD else NEGATIVE_LABEL
        self.write({"label": label, "score": score, "threshold": THRESHOLD})


class ComparisonHandler(JsonHandler):
    def initialize(self, bundle):
        self.bundle = bundle

    def prepare(self):
        if self.bundle is None:
            raise HTTPError(
                503,
                reason="Comparison models are unavailable. Run python -m src.train_comparison.",
            )


class ComparisonPredictionHandler(ComparisonHandler):
    def post(self):
        flux = read_prediction_flux(self.request)
        self.write(predict_comparison(self.bundle, flux))


class ComparisonValidationHandler(ComparisonHandler):
    def get(self):
        self.write(comparison_metadata(self.bundle))


async def serve(port):
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError as error:
        raise SystemExit(
            "Run python -m src.train to create the model first."
        ) from error

    comparison_bundle = None
    try:
        comparison_bundle = load_comparison()
    except FileNotFoundError:
        pass
    except Exception:
        logger.exception("Could not load the comparison model bundle.")

    app = Application(
        [
            (
                r"/()",
                StaticFileHandler,
                {"path": str(WEB_ROOT), "default_filename": "index.html"},
            ),
            (r"/health", HealthHandler),
            (r"/examples/([a-z0-9-]+)", ExampleHandler),
            (r"/curves/csv", CsvHandler),
            (r"/predict", PredictionHandler, {"model": model}),
            (
                r"/comparison/predict",
                ComparisonPredictionHandler,
                {"bundle": comparison_bundle},
            ),
            (
                r"/comparison/validation",
                ComparisonValidationHandler,
                {"bundle": comparison_bundle},
            ),
        ],
        static_path=str(WEB_ROOT),
    )
    server = HTTPServer(app, max_body_size=256 * 1024, body_timeout=10)
    server.listen(port, address="127.0.0.1")
    print(f"Kepler API listening at http://127.0.0.1:{port}", flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        server.stop()
        await server.close_all_connections()


def main():
    parser = argparse.ArgumentParser(description="Run the local Kepler prediction API.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        asyncio.run(serve(args.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
