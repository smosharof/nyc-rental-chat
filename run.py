import os
import uvicorn

if __name__ == "__main__":
    # Cloud Run sets PORT; local defaults to 8080
    port = int(os.getenv("PORT", "8080"))

    # Turn reload on only if explicitly requested (dev)
    reload = os.getenv("RELOAD", "0") == "1"

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        reload=reload,
        # Critical: don't watch your virtualenv
        reload_excludes=[".venv/*", "**/.venv/*", "**/__pycache__/*"],
    )