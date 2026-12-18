"""Read-only archive, rerun and bilingual table checks. Run after the documented nodes."""
import csv
import re
from statistics import fmean

from experiments.night_state import ARCHIVE, RESULTS, ROOT, SEED, read, sha


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_files(root, hashes):
    require(hashes, f"empty manifest: {root}")
    for name, digest in hashes.items():
        require(sha(root / name) == digest, f"hash mismatch: {root / name}")
    print(root.name, len(hashes), "hashes OK")


def archives():
    verify_files(ROOT, read(ROOT / "tests/archive_sha256.json"))
    for path in sorted(ARCHIVE.glob("*/audit_manifest.json")):
        data = read(path)
        if "sha256" in data:
            verify_files(path.parent, data["sha256"])
        sources = data.get("source_sha256", data.get("engine_and_script_sha256"))
        changed = [k for k, h in sources.items()
                   if not (ROOT / k).is_file() or sha(ROOT / k) != h]
        print(path.parent.name, "historical source differences:", changed)


def checked_node(folder):
    report = read(folder / "manifest.json")
    require(report["status"] == "PASS" and report["seed"] == SEED, folder)
    verify_files(folder, report["sha256"])
    return report["summary"]


def compare(folder, file="results.csv"):
    original = ARCHIVE / folder.relative_to(RESULTS)
    checked_node(folder)
    if file == "results.csv":
        for name in ("mean.json", "cvar10.json"):
            require(read(folder / name) == read(original / name), folder / name)
    rows = []
    drift = 0.
    with (original / file).open() as old, (folder / file).open() as new:
        for i, (a, b) in enumerate(zip(csv.DictReader(old), csv.DictReader(new), strict=True)):
            gap = abs(float(a["nr_drop"]) - float(b["nr_drop"]))
            require(gap <= 1e-10, (folder, i, gap))
            drift = max(drift, gap)
            require(a.keys() == b.keys(), (folder, i, "columns"))
            for k in a:
                if k != "nr_drop":
                    require(a[k] == b[k], (folder, i, k, a[k], b[k]))
            rows.append(b)
    require(rows, folder)
    print(folder.name, file, len(rows), "identical except max nr_drop delta", drift)
    return rows


def table(number, rows, factor, metrics, count):
    source = (ROOT / "paper/reframe/body_5a_experiments.tex").read_text(encoding="utf8")
    body = source.split(r"\mtable{" + str(number) + "}", 1)[1].split("\n}", 1)[0]
    cells = re.findall(r"^\$.*$", body, re.M)
    require(len(cells) == 4, number)
    for line in cells:
        q, level, *targets = map(float, re.findall(r"\$([0-9.]+)\$", line))
        group = [r for r in rows if float(r["content_vis"]) == q and float(r[factor]) == level]
        require(len(group) == count, (number, q, level))
        for k, target in zip(metrics.split(), targets, strict=True):
            value = fmean(float(r[k]) for r in group)
            require(round(value, 6) == target, (number, q, level, k, value, target))
    print("Table", number, "20 values OK")


if __name__ == "__main__":
    archives()
    peer = RESULTS / "megumi_n8_t8_ext"
    org = RESULTS / "bureaucracy_n8_t16"
    smoke = checked_node(peer / "_fast_smoke")
    first = checked_node(org / "_fast_smoke/CP-2A")
    second = checked_node(org / "_fast_smoke/CP-2B")
    checked_node(org / "anchor")
    require((smoke["wired"], first["wired"], first["extra"]) == (17, 29, 2), "wiring")
    require(first["exact"]["max_abs_error"] == 0., "full-support check")
    for summary in (smoke, first, second):
        require(summary["oos"]["zero"]["status"] == "PASS", "zero-shift oracle")
    table(2, compare(peer / "suite_g"), "M_src_attr",
          "contact_only full_content wrong_source u_win cvar_u_win", 160)
    compare(org / "h_a")
    table(1, compare(org / "h_i"), "bypass_meta_vis",
          "contact_only u_escalation u_conceal u_merit_promo cvar_u_merit_promo", 40)
    compare(org / "h_i", "grid.csv")
