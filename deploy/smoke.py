"""Exercise a fresh local HTTPS deployment without production data or provider calls."""

import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import ssl
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    project = "regenrag-check-" + secrets.token_hex(6)
    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder)
        (base / "empty.env").touch()
        password = secrets.token_urlsafe(30)
        salt = secrets.token_bytes(16)
        digest = hashlib.scrypt(password.encode(), salt=salt, n=32768, r=8, p=3,
                                maxmem=64 * 1024 * 1024, dklen=32)
        env_file = base / "test.env"
        env_file.write_text(
            f"APP_USERS=smoke:{salt.hex()}:{digest.hex()}\n"
            "EMAIL_ACCOUNTS_ENABLED=true\nSMTP_HOST=127.0.0.1\nSMTP_USERNAME=offline\n"
            f"SMTP_PASSWORD={secrets.token_hex(20)}\nSMTP_FROM=accounts@example.com\n"
            "SMTP_MAX_CONCURRENCY=1\nSMTP_REQUESTS_PER_MINUTE=1\n"
            "LLM_PROVIDER=ollama\nLLM_MODEL=offline-fixture\nHF_HUB_OFFLINE=1\n",
            encoding="utf-8",
        )
        overlay = base / "check.yml"
        overlay.write_text("""services:
  edge:
    ports: !override ["127.0.0.1::443"]
  frontend:
    ports: !override []
    image: regenrag-hardening-frontend:check
  backend:
    image: regenrag-hardening-backend:check
""", encoding="utf-8")
        env = dict(os.environ, PUBLIC_DOMAIN="localhost", POSTGRES_PASSWORD=secrets.token_hex(32),
                   POSTGRES_DB="checkdb", POSTGRES_USER="checkuser", UPLOAD_MOUNT="uploads",
                   PROCESSED_MOUNT="processed", BACKEND_ENV_FILE=env_file.as_posix(),
                   METRICS_ENABLED="false", METRICS_TOKEN="", RATE_LIMIT_REQUESTS_PER_MINUTE="60")
        command = ["docker", "compose", "--env-file", str(base / "empty.env"),
                   "-p", project, "-f", "docker-compose.yml", "-f", str(overlay), "--profile", "tls"]

        def compose(*args: str, capture: bool = False) -> str:
            result = subprocess.run([*command, *args], cwd=ROOT, env=env, check=True,
                                    text=True, stdout=subprocess.PIPE if capture else None)
            return result.stdout or ""

        compose("config", "--quiet")
        compose("build", "backend", "frontend")
        try:
            compose("up", "--no-build", "--wait", "--wait-timeout", "300")
            port = int(compose("port", "edge", "443", capture=True).strip().split(":")[-1])
            # Only trust this disposable Caddy instance's local certificate authority.
            ca = base / "ca.crt"
            compose("cp", "edge:/data/caddy/pki/authorities/local/root.crt", str(ca))
            tls = ssl.create_default_context(cafile=str(ca))
            cookie = ""

            def check(method: str, path: str, expected: int, data: dict | None = None) -> dict | list:
                nonlocal cookie
                conn = http.client.HTTPSConnection("localhost", port, context=tls, timeout=15)
                try:
                    headers = {"Content-Type": "application/json", "X-ReGenRAG": "1", "Cookie": cookie}
                    conn.request(method, path, json.dumps(data) if data is not None else None, headers)
                    response = conn.getresponse()
                    if response.status != expected:
                        raise RuntimeError(f"{method} {path} returned {response.status}, expected {expected}")
                    if method == "POST" and path.endswith("/login"):
                        cookie = response.getheader("Set-Cookie", "").partition(";")[0]
                    body = response.read()
                    return json.loads(body) if body and expected < 300 and path.startswith("/api/") else {}
                finally:
                    conn.close()

            for attempt in range(10):
                try:
                    check("GET", "/ready", 200)
                    break
                except (OSError, RuntimeError):
                    if attempt == 9:
                        raise
                    time.sleep(2)
            check("GET", "/", 200)
            check("GET", "/metrics", 404)
            check("GET", "/api/v1/evaluation/overview", 401)
            state = check("GET", "/api/v1/auth/session", 200)
            if not state.get("email_accounts") or not state.get("operator_login") or state.get("local_mail"):
                raise RuntimeError("Expected production email and operator accounts")
            # This address has no account. No email should be sent by this test.
            email = {"email": "offline@example.com"}
            check("POST", "/api/v1/auth/forgot-password", 202, email)
            check("POST", "/api/v1/auth/signup", 429, email)
            check("POST", "/api/v1/auth/verify-email", 422, {**email, "token": "", "password": password})
            check("POST", "/api/v1/auth/login", 200, {"username": "smoke", "password": password})
            workspace = check("POST", "/api/v1/sessions", 201)
            check("GET", "/api/v1/evaluation/overview", 200)
            check("GET", "/api/v1/evaluation/documents", 200)
            check("DELETE", "/api/v1/sessions/" + workspace["session_id"], 204)
            check("POST", "/api/v1/auth/logout", 204)
            check("GET", "/api/v1/evaluation/overview", 401)
            print("PASS: local TLS, frontend, readiness, authentication, workspace and evaluation routes")
        finally:
            # The random project owns only the disposable check database and volumes.
            compose("down", "--volumes", "--timeout", "10")


if __name__ == "__main__":
    main()
