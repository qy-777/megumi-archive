import ast
import hashlib
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Boundaries(unittest.TestCase):
    def test_archives(self):
        recorded = json.loads((ROOT/"tests/archive_sha256.json").read_text())
        for path, digest in recorded.items():
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),digest,path)

    def test_no_application_imports(self):
        forbidden = {"scenarios","experiments","api"}
        terms = re.compile(r"megumi|suitor|respond_d|bystander|u_distract|d_motive|n8_t8",re.I)
        self.assertNotRegex((ROOT.parents[1]/"docs/ENGINE.md").read_text(encoding="utf8"),terms)
        for folder in ("core","solvers"):
            for path in (ROOT/folder).rglob("*.py"):
                source = path.read_text(encoding="utf8")
                self.assertNotRegex(source,terms)
                for node in ast.walk(ast.parse(source)):
                    if isinstance(node,ast.ImportFrom):
                        self.assertNotIn((node.module or "").split(".")[0],forbidden)
                    elif isinstance(node,ast.Import):
                        for alias in node.names:
                            self.assertNotIn(alias.name.split(".")[0],forbidden)
