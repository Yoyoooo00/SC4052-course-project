from __future__ import annotations

import logging
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

from flask import Flask, render_template, request

from summarizer import compare_models, summarize_pdf


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


@app.route("/", methods=["GET"])
def index():
    logger.info("Rendering home page.")
    return render_template("index.html")


@app.route("/summarize", methods=["POST"])
def summarize():
    started_at = time.perf_counter()
    uploaded_file = request.files.get("paper")
    model_name = request.form.get("model_name", "llama3.2:3b")
    compare_mode = request.form.get("compare_mode") == "on"
    compare_model = request.form.get("compare_model", "qwen2.5:3b")
    summary_style = request.form.get("summary_style", "academic")
    logger.info(
        "Received summarize request. model=%s compare_mode=%s compare_model=%s summary_style=%s",
        model_name,
        compare_mode,
        compare_model,
        summary_style,
    )

    if uploaded_file is None or uploaded_file.filename == "":
        logger.warning("Summarize request missing file upload.")
        return render_template(
            "index.html",
            error="Please upload a PDF file first.",
            selected_model=model_name,
            selected_compare_model=compare_model,
            compare_mode=compare_mode,
            selected_summary_style=summary_style,
        )

    if not uploaded_file.filename.lower().endswith(".pdf"):
        logger.warning("Rejected non-PDF upload: %s", uploaded_file.filename)
        return render_template(
            "index.html",
            error="This demo only accepts PDF files.",
            selected_model=model_name,
            selected_compare_model=compare_model,
            compare_mode=compare_mode,
            selected_summary_style=summary_style,
        )

    suffix = Path(uploaded_file.filename).suffix or ".pdf"
    with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        uploaded_file.save(temp_file)
        temp_path = Path(temp_file.name)
    logger.info("Saved upload '%s' to temp path %s", uploaded_file.filename, temp_path)

    try:
        if compare_mode and compare_model and compare_model != model_name:
            logger.info(
                "Running compare mode for '%s' with primary=%s secondary=%s",
                uploaded_file.filename,
                model_name,
                compare_model,
            )
            comparison = compare_models(
                temp_path,
                primary_model=model_name,
                secondary_model=compare_model,
                summary_style=summary_style,
            )
            logger.info(
                "Compare mode finished for '%s' in %.2fs",
                uploaded_file.filename,
                time.perf_counter() - started_at,
            )
            return render_template(
                "index.html",
                comparison=comparison,
                filename=uploaded_file.filename,
                selected_model=model_name,
                selected_compare_model=compare_model,
                compare_mode=compare_mode,
                selected_summary_style=summary_style,
            )

        logger.info(
            "Running single-model summary for '%s' with model=%s style=%s",
            uploaded_file.filename,
            model_name,
            summary_style,
        )
        summary = summarize_pdf(
            temp_path,
            model_name=model_name,
            summary_style=summary_style,
        )
    except ValueError as exc:
        logger.exception("Summarization failed for '%s': %s", uploaded_file.filename, exc)
        return render_template(
            "index.html",
            error=str(exc),
            selected_model=model_name,
            selected_compare_model=compare_model,
            compare_mode=compare_mode,
            selected_summary_style=summary_style,
        )
    finally:
        temp_path.unlink(missing_ok=True)
        logger.info("Deleted temp file %s", temp_path)

    logger.info(
        "Single-model summary finished for '%s' in %.2fs using engine=%s",
        uploaded_file.filename,
        time.perf_counter() - started_at,
        summary["stats"]["engine"],
    )
    return render_template(
        "index.html",
        summary=summary,
        filename=uploaded_file.filename,
        selected_model=model_name,
        selected_compare_model=compare_model,
        compare_mode=compare_mode,
        selected_summary_style=summary_style,
    )


if __name__ == "__main__":
    app.run(debug=True)
