"""FastAPI application: JSON API under /api plus the static single-page frontend."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import MAX_DESCRIPTION_CHARS, MAX_TEST_CHARS, MAX_TESTS, MIN_DESCRIPTION_CHARS, Settings
from .errors import AppError
from .inference import CodeGenerator, ModelNotAvailableError, PromptTooLongError, TextGenerator
from .prompting import build_messages, extract_code, has_code_block
from .sandbox import run_in_sandbox
from .schemas import ExecutionReport, GenerateRequest, GenerateResponse, GenerationInfo, HealthResponse, Limits

logger = logging.getLogger("app")
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _error(status: int, code: str, message: str, **extra) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, **extra}})


def create_app(settings: Optional[Settings] = None, generator: Optional[TextGenerator] = None) -> FastAPI:
    """Application factory. `generator` can be injected (tests); otherwise the trained model is loaded at startup."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # The model is loaded exactly once, here, and shared by all requests.
        if app.state.generator is None:
            try:
                app.state.generator = CodeGenerator.load(settings)
            except ModelNotAvailableError as exc:
                app.state.load_error = str(exc)
                logger.error("Starting WITHOUT a model: %s", exc)
        yield
        if app.state.generator is not None:
            app.state.generator.close()
            app.state.generator = None
            logger.info("Model released")

    app = FastAPI(
        title="MBPP code generator",
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.generator = generator
    app.state.load_error = None

    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        return _error(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {
                "field": ".".join(str(part) for part in err["loc"][1:]) or "body",
                "message": str(err["msg"]).removeprefix("Value error, "),
            }
            for err in exc.errors()
        ]
        message = details[0]["message"] if details else "Invalid request."
        return _error(422, "invalid_input", message, details=details)  # never echoes the submitted values

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error", exc_info=exc)
        return _error(500, "internal_error", "Something went wrong on the server. Please try again.")

    @app.get("/api/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        state = request.app.state
        gen: Optional[TextGenerator] = state.generator
        return HealthResponse(
            status="ok" if gen else "degraded",
            model_loaded=gen is not None,
            model=gen.model_name if gen else None,
            device=gen.device if gen else None,
            code_execution=state.settings.enable_code_execution,
            message=None if gen else state.load_error or "The model is not loaded.",
            limits=Limits(
                min_description_chars=MIN_DESCRIPTION_CHARS,
                max_description_chars=MAX_DESCRIPTION_CHARS,
                max_tests=MAX_TESTS,
                max_test_chars=MAX_TEST_CHARS,
            ),
        )

    @app.post("/api/generate", response_model=GenerateResponse)
    def generate(payload: GenerateRequest, request: Request) -> GenerateResponse:
        state = request.app.state
        gen: Optional[TextGenerator] = state.generator
        if gen is None:
            raise AppError(503, "model_unavailable", state.load_error or "The model is not loaded.")
        if payload.run_tests and not state.settings.enable_code_execution:
            raise AppError(400, "code_execution_disabled", "Running tests is disabled on this server.")

        # As in training, the prompt shows the model only the first example test.
        first_test = payload.example_tests[0] if payload.example_tests else None
        messages = build_messages(payload.description, first_test)
        try:
            result = gen.generate(messages)
        except PromptTooLongError as exc:
            raise AppError(422, "input_too_long", str(exc)) from exc
        except Exception:  # noqa: BLE001 - the user gets a generic message; the traceback goes to the log
            logger.exception("Generation failed")
            raise AppError(500, "generation_failed", "The model could not generate an answer. Please try again.") from None

        code = extract_code(result.raw_output)
        report = None
        if payload.run_tests:
            outcome = run_in_sandbox(code, payload.example_tests)  # all tests, as in the Part A reward
            report = ExecutionReport(passed=outcome.passed, total=outcome.total, status=outcome.status, detail=outcome.detail)
        logger.info("generated %d tokens in %.1fs (tests: %s)", result.new_tokens, result.seconds, report and f"{report.passed}/{report.total}")
        return GenerateResponse(
            code=code,
            found_code_block=has_code_block(result.raw_output),
            raw_output=result.raw_output,
            generation=GenerationInfo(
                new_tokens=result.new_tokens,
                truncated=result.truncated,
                seconds=result.seconds,
                device=gen.device,
                model=gen.model_name,
            ),
            tests=report,
        )

    # Static frontend last, so it never shadows /api routes.
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")
    return app


app = create_app()
