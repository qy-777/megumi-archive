"""Local WSGI demo. Mount application on the UI's origin for deployment."""
import json
from wsgiref.simple_server import make_server

from tests.toy_fixture.engine import describe, run

PATH = "/api/v1/minimal_toy"


def application(env, respond):
    def reply(status, data):
        body = json.dumps(data, allow_nan=False).encode()
        respond(status, [("Content-Type", "application/json"), ("Content-Length", str(len(body)))])
        return [body]
    if env["PATH_INFO"] != PATH:
        return reply("404 Not Found", {"error": "Unknown scenario"})
    if env["REQUEST_METHOD"] == "GET":
        return reply("200 OK", describe())
    if env["REQUEST_METHOD"] != "POST":
        return reply("405 Method Not Allowed", {"error": "Use GET or POST"})
    if env.get("CONTENT_TYPE", "").partition(";")[0].strip() != "application/json":
        return reply("415 Unsupported Media Type", {"error": "Expected application/json"})
    try:
        length = int(env.get("CONTENT_LENGTH") or "0")
        if not 1 <= length <= 1048576:
            raise ValueError("Invalid body size")
        request = json.loads(env["wsgi.input"].read(length))
        return reply("200 OK", run(request))
    except (ValueError, OverflowError, RecursionError) as exc:
        return reply("400 Bad Request", {"error": str(exc)})


if __name__ == "__main__":
    with make_server("127.0.0.1", 8765, application) as server:
        print("http://127.0.0.1:8765"+PATH, flush=True)
        server.serve_forever()
