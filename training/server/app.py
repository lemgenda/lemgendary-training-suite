"""FastAPI Sidecar Daemon Application Factory and Lifespan Manager.

Runs on the training-suite port from the shared ecosystem file, exposing REST and WebSocket
endpoints for background training, evaluations, checkpoint telemetry, and GUI integration.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.security.api_key import APIKeyHeader

from training.ecosystem import TRAINING_SERVICE, service_port
from training.server.jobs import JobManager
from training.server.routes import (
    config as config_route,
)
from training.server.routes import (
    datasets as datasets_route,
)
from training.server.routes import (
    env as env_route,
)
from training.server.routes import (
    gui as gui_route,
)
from training.server.routes import (
    gui_registry as gui_registry_route,
)
from training.server.routes import (
    health as health_route,
)
from training.server.routes import (
    jobs as jobs_route,
)
from training.server.routes import (
    models as models_route,
)
from training.server.routes import (
    notebooks as notebooks_route,
)
from training.server.routes import (
    soup as soup_route,
)
from training.server.routes import (
    training as training_route,
)
from training.server.routes import (
    ws as ws_route,
)
from training.server.security import AUTH_TOKEN_HEADER, install_security
from training.server.state import ServerState
from training.utils.paths import get_project_root
from training.version import __version__

logger = logging.getLogger("lemtrain.server")

security_bearer = HTTPBearer(auto_error=False)
security_header = APIKeyHeader(name=AUTH_TOKEN_HEADER, auto_error=False)


async def verify_auth_token(
    request: Request,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Security(security_bearer)] = None,
    api_key: Annotated[str | None, Security(security_header)] = None,
) -> bool:
    """Validate bearer or header token against local server secret."""
    # Allow open paths
    path = request.url.path
    if path in ("/api/health", "/docs", "/openapi.json", "/redoc") or path.startswith("/api/ws/"):
        return True

    state: ServerState = request.app.state.server_state
    token = bearer.credentials if bearer else api_key

    if not token or not state.verify_token(token):
        # Check if running in relaxed local-dev mode without tokens
        if not getattr(request.app.state, "enforce_auth", True):
            return True
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid LemTrain authentication token",
        )
    return True


def create_app(project_root: Path | None = None, enforce_auth: bool = False) -> FastAPI:
    """Create and configure FastAPI application instance."""
    root = project_root or get_project_root()
    server_state = ServerState(project_root=root)
    job_manager = JobManager(state=server_state)

    @asynccontextmanager
    async def lifespan(_application: FastAPI) -> AsyncGenerator[None]:
        # Startup sequence
        logger.info(
            "Initializing LemGendary Training Suite Sidecar Daemon on port %d...",
            service_port(TRAINING_SERVICE),
        )
        server_state.write_pid()
        token = server_state.get_or_create_token()
        recovered = server_state.recover_orphaned_jobs()
        if recovered > 0:
            logger.warning("Recovered %d orphaned jobs from previous daemon run.", recovered)

        job_manager.set_event_loop(asyncio.get_running_loop())
        logger.info("Daemon ready. Local token: %s...", token[:8])

        yield

        # Shutdown sequence
        logger.info("Shutting down LemGendary Training Suite Sidecar Daemon...")
        job_manager.shutdown()
        server_state.clear_pid()
        logger.info("Daemon terminated cleanly.")

    openapi_tags = [
        {"name": "health", "description": "Daemon health, uptime, and accelerator status."},
        {"name": "config", "description": "Configuration and canonical training presets."},
        {"name": "jobs", "description": "Persistent asynchronous job queue and log streaming."},
        {"name": "models", "description": "Model registry, parameters, and architecture audit."},
        {
            "name": "notebooks",
            "description": "Jupyter training, inference, and usage notebook generation.",
        },
        {
            "name": "training",
            "description": "In-process training, evaluation, and export job dispatch.",
        },
        {"name": "datasets", "description": "Compiled datasets and manifold exploration."},
        {"name": "env", "description": "Hardware telemetry and host resources."},
        {
            "name": "gui",
            "description": "Desktop GUI dashboard aggregation and quick-dispatch endpoints.",
        },
        {"name": "ws", "description": "Real-time WebSocket telemetry and event feeds."},
    ]

    application = FastAPI(
        title="LemGendary Model Training Suite Sidecar API",
        version=__version__,
        description=(
            "Local background daemon coordinating training runs, evaluations, "
            "exports, and telemetry."
        ),
        openapi_tags=openapi_tags,
        lifespan=lifespan,
    )

    application.state.server_state = server_state
    application.state.job_manager = job_manager
    application.state.enforce_auth = enforce_auth

    # Closed CORS allow-list plus browser-origin guard (outermost middleware).
    install_security(application)

    # Attach route modules
    dependencies = [Depends(verify_auth_token)] if enforce_auth else []

    application.include_router(health_route.router, prefix="/api")
    application.include_router(config_route.router, prefix="/api", dependencies=dependencies)
    application.include_router(jobs_route.router, prefix="/api", dependencies=dependencies)
    application.include_router(models_route.router, prefix="/api", dependencies=dependencies)
    application.include_router(soup_route.router, prefix="/api", dependencies=dependencies)
    application.include_router(notebooks_route.router, prefix="/api", dependencies=dependencies)
    application.include_router(training_route.router, prefix="/api", dependencies=dependencies)
    application.include_router(datasets_route.router, prefix="/api", dependencies=dependencies)
    application.include_router(env_route.router, prefix="/api", dependencies=dependencies)
    application.include_router(gui_route.router, prefix="/api", dependencies=dependencies)
    application.include_router(gui_registry_route.router, prefix="/api", dependencies=dependencies)
    application.include_router(ws_route.router, prefix="/api")

    return application


@functools.cache
def get_app() -> FastAPI:
    """Return singleton FastAPI app instance, creating it lazily if not yet initialized."""
    return create_app()


def __getattr__(name: str) -> Any:
    """Lazily instantiate module-level app when requested by ASGI servers."""
    if name == "app":
        return get_app()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
