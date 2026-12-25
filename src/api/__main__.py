"""`python -m src.api` starts the server on the host and port of configs/config.yaml."""

import uvicorn

from src.config import load_config

if __name__ == "__main__":
    api = load_config()["api"]
    print(f"Interface: http://{api['host']}:{api['port']}")
    print(f"Swagger:   http://{api['host']}:{api['port']}/docs")
    uvicorn.run("src.api.main:app", host=api["host"], port=api["port"])
