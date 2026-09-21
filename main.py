"""Entrypoint for the CORA authenticated API."""

from app.api.app import create_app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
