import io
import json
from unittest import TestCase

from tests.toy_fixture.engine import describe, run
from tests.toy_fixture.__main__ import application, PATH


class ApiTests(TestCase):
    def test_round_trip(self):
        self.assertEqual(len(describe()["infosets"]), 4)
        cases = [{"budget": 0}, {"budget": 1}]
        for mode in ("preview", "solve"):
            result = run(dict(mode=mode, cases=cases), device="cpu")
            data = json.loads(json.dumps(result, allow_nan=False))
            self.assertEqual(data["legal"][0][0], [True, False])
            self.assertEqual(data["policy"][0][0], [1., 0.])
            replay = run(dict(mode="evaluate", cases=cases, policy=data["policy"]), device="cpu")
            self.assertEqual(replay["utilities"], data["utilities"])
            self.assertNotIn("epsilon", replay)

    def test_validation(self):
        for req in ({"cases": [{"fidelity": 2}]}, {"cases": [{"budget": True}]},
                    {"mode": "evaluate"}, {"mode": "solve", "iterations": -1},
                    {"mode": "solve", "weights": [[1.]]}, {"cases": [{}]*257}):
            with self.assertRaises(ValueError):
                run(req, device="cpu")

    def test_http(self):
        for method, body, expected in (("GET", b"", "200"), ("POST", b'{"cases":[]}', "400"),
                                       ("POST", b'{"mode":"preview"}', "200")):
            status = []
            env = {"PATH_INFO": PATH, "REQUEST_METHOD": method, "CONTENT_TYPE": "application/json",
                   "CONTENT_LENGTH": str(len(body)), "wsgi.input": io.BytesIO(body)}
            payload = json.loads(b"".join(application(env, lambda s, h: status.append(s))))
            self.assertEqual(status[0][:3], expected)
            self.assertIn("error" if expected == "400" else "version", payload)
