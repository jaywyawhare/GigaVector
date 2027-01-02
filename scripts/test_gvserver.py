#!/usr/bin/env python3
"""Drive a real gvserver process over HTTP: test_gvserver.py BINARY [name...]"""
import concurrent.futures, http.client, json, os, pathlib, re, shutil, signal, socket
import subprocess, sys, tempfile, time, urllib.parse

ROOT = pathlib.Path(__file__).resolve().parent.parent
KEY = "server-test-key"
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """One gvserver on a scratch directory."""

    def __init__(self, binary, **env):
        self.binary, self.env = binary, env
        self.dir = tempfile.mkdtemp(prefix="gvserver_")
        self.proc = None
        self.start()

    def start(self, tries=5, **env):
        self.env.update(env)
        self.port = free_port()
        full = {"PATH": os.environ.get("PATH", ""), "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
                "GV_DATA_DIR": self.dir, "GV_DIMENSION": "4", "GV_INDEX": "flat", "GV_BIND": "127.0.0.1",
                "GV_PORT": str(self.port), "GV_API_KEY": KEY, **self.env}
        full = {k: v for k, v in full.items() if v is not None}
        self.log = open(os.path.join(self.dir, "log"), "a")
        self.proc = subprocess.Popen([self.binary], env=full, stdout=self.log, stderr=self.log)
        for _ in range(200):
            if self.proc.poll() is not None:
                if tries > 1 and f"failed to start on 127.0.0.1:{self.port}" in self.logs():
                    return self.start(tries - 1)
                raise AssertionError("gvserver exited: " + self.logs())
            try:
                if self.call("GET", "/livez")[0] == 200:
                    return
            except OSError:
                time.sleep(0.05)
        raise AssertionError("gvserver did not start: " + self.logs())

    def logs(self):
        with open(os.path.join(self.dir, "log")) as f:
            return f.read()[-2000:]

    def call(self, method, path, body=None, key=KEY, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {"X-API-Key": key} if key else {}
        data = raw if raw is not None else json.dumps(body) if body is not None else None
        c.request(method, path, data, headers)
        r = c.getresponse()
        text = r.read()
        c.close()
        try:
            return r.status, json.loads(text)
        except ValueError:
            return r.status, text.decode(errors="replace")

    def ok(self, method, path, body=None, status=200, key=KEY):
        got, data = self.call(method, path, body, key)
        assert got == status, f"{method} {path}: {got} {data}, want {status}"
        return data

    def metric(self, name):
        text = self.ok("GET", "/metrics")
        return float(re.search(rf"^{name} (\S+)$", text, re.M).group(1))

    def stop(self, sig=signal.SIGTERM):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(sig)
            self.proc.wait(30)
        self.log.close()
        return self.proc.returncode

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop(signal.SIGKILL)
        shutil.rmtree(self.dir, ignore_errors=True)


def until(check, seconds, what):
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return
        time.sleep(0.1)
    raise AssertionError("timed out waiting for " + what)


@test
def maintenance_compacts_and_checkpoints(binary):
    with Server(binary, GV_MAINTENANCE_INTERVAL="1", GV_MAINTENANCE_WAL_BYTES="4096") as s:
        s.ok("POST", "/vectors", {"vectors": [{"id": f"v{i}", "data": [i, 1, 2, 3]} for i in range(200)]}, 201)
        wal = os.path.join(s.dir, "gigavector.db.wal")
        assert os.path.getsize(wal) > 4096
        for i in range(150):
            s.ok("DELETE", f"/vectors/id/v{i}")
        until(lambda: s.metric("gigavector_deleted_vectors") == 0, 10, "compaction")
        until(lambda: os.path.getsize(wal) < 4096, 10, "a log checkpoint")
        assert s.ok("GET", "/health/details")["live_vector_count"] == 50
        assert s.stop() == 0


@test
def health_survives_deletes(binary):
    with Server(binary, GV_MAINTENANCE_INTERVAL="0") as s:
        s.ok("POST", "/vectors", {"vectors": [{"data": [i, 1, 2, 3]} for i in range(10)]}, 201)
        for i in range(8):
            s.ok("DELETE", f"/vectors/{i}")
        for path in ("/livez", "/readyz", "/health"):
            s.ok("GET", path, key=None)


@test
def long_queries_are_refused(binary):
    with Server(binary) as s:
        s.ok("POST", "/vectors", {"vectors": [{"data": [i, 1, 2, 3]} for i in range(3)]}, 201)
        s.ok("GET", "/vectors?limit=2&filter=" + "(" * 5000, status=400)
        s.ok("GET", "/vectors?limit=2&filter=" + "(" * 22000, status=414)
        assert s.ok("GET", "/vectors?limit=2")["count"] == 2


@test
def deploy_files_are_safe_by_default(_binary):
    compose = (ROOT / "docker-compose.yml").read_text()
    live = [l for l in compose.splitlines() if not l.strip().startswith("#")]
    assert not any("GV_ALLOW_UNAUTH" in l for l in live), "compose allows unauthenticated writes"
    assert any("GV_API_KEY" in l for l in live), "compose sets no key"
    chart = ROOT / "deploy/helm/gigavector"
    if shutil.which("helm"):
        text = subprocess.run(["helm", "template", "x", str(chart), "--set", "server.apiKey=k"],
                              capture_output=True, text=True, check=True).stdout
    else:
        text = (chart / "templates/statefulset.yaml").read_text()
    probe = {k: p for k, p in re.findall(r"(\w+Probe):\s+httpGet:\s+path: (\S+)", text)}
    assert probe == {"startupProbe": "/livez", "livenessProbe": "/livez", "readinessProbe": "/readyz"}, probe


@test
def string_ids_over_http(binary):
    with Server(binary, GV_TEXT_FIELD="body") as s:
        odd = "a/b c?d#e%f"
        path = "/vectors/id/" + urllib.parse.quote(odd, safe="")
        s.ok("PUT", "/collections/x", {"dimension": 4}, 201)
        for base in ("", "/collections/x"):
            s.ok("POST", base + "/vectors", {"id": odd, "data": [1, 2, 3, 4], "metadata": {"body": "red fox"}}, 201)
            assert s.ok("GET", base + path)["id"] == odd
            s.ok("PUT", base + path, {"metadata": {"n": 1}})
            hit = s.ok("POST", base + "/search", {"query": [1, 2, 3, 4], "k": 1})["results"][0]
            assert hit["id"] == odd and hit["metadata"]["n"] == "1", hit
            s.ok("DELETE", base + path)
            s.ok("GET", base + path, status=404)
        s.ok("GET", "/vectors/id/a%00b", status=400)
        s.ok("GET", "/vectors?filter=" + urllib.parse.quote('n == "1"') + "&limit=5")
        s.ok("GET", "/vectors/id/", status=404)
        s.ok("GET", "/collections/%2e%2e/vectors", status=404)
        s.ok("PUT", "/collections/..%2fx", {"dimension": 4}, 404)


@test
def collections_survive_a_crash(binary):
    with Server(binary, GV_MAX_OPEN_COLLECTIONS="2") as s:
        for i in range(5):
            s.ok("PUT", f"/collections/c{i}", {"dimension": 4, "index": "flat"}, 201)
            s.ok("POST", f"/collections/c{i}/vectors", {"id": f"r{i}", "data": [i, 0, 0, 0]}, 201)
        s.ok("DELETE", "/collections/c4")
        s.stop(signal.SIGKILL)
        s.start()
        names = [c["name"] for c in s.ok("GET", "/collections")["collections"]]
        assert names == ["c0", "c1", "c2", "c3"], names
        for i in range(4):
            assert s.ok("GET", f"/collections/c{i}/vectors/id/r{i}")["data"] == [i, 0, 0, 0]
            s.ok("GET", f"/collections/c{i}/vectors/id/r{(i + 1) % 4}", status=404)
        s.ok("POST", "/collections/c4/search", {"query": [0, 0, 0, 0]}, 404)
        s.ok("POST", "/save", {"filepath": "collections/c0.gvdb"}, 400)
        assert not [f for f in os.listdir(os.path.join(s.dir, "collections")) if f.startswith("c4")]


@test
def metric_is_the_default_of_searches(binary):
    rows = {"vectors": [{"id": "far", "data": [9, 9, 0, 0]}, {"id": "near", "data": [1, 0, 0, 0]}]}
    first = lambda path, **more: s.ok("POST", path + "/search", {"query": [1, 1, 0, 0], "k": 1, **more})["results"][0]
    with Server(binary, GV_INDEX="hnsw", GV_METRIC="cosine") as s:
        s.ok("POST", "/vectors", rows, 201)
        assert first("")["id"] == "far" and first("", distance="euclidean")["id"] == "near"
        made = s.ok("PUT", "/collections/dot", {"dimension": 4, "metric": "dot_product"}, 201)
        assert made["metric"] == "dot_product", made
        assert s.ok("PUT", "/collections/l2", {"dimension": 4}, 201)["metric"] == "euclidean"
        s.ok("PUT", "/collections/bad", {"dimension": 4, "metric": "cos"}, 400)
        for name in ("dot", "l2"):
            s.ok("POST", f"/collections/{name}/vectors", rows, 201)
        s.stop(signal.SIGKILL)
        s.start()
        assert s.ok("GET", "/collections/dot")["metric"] == "dot_product"
        assert first("/collections/dot")["distance"] == -18
        assert first("/collections/l2")["id"] == "near"


@test
def keys_file_limits_each_key(binary):
    def new_key():
        out = subprocess.run([binary, "new-key"], capture_output=True, text=True, check=True).stdout.split()
        return out[1], out[3]

    with tempfile.TemporaryDirectory() as d:
        (r, rh), (w, wh) = new_key(), new_key()
        keys = os.path.join(d, "keys.json")
        pathlib.Path(keys).write_text(json.dumps({"keys": [
            {"id": "reader", "sha256": rh, "permissions": {"docs": "read"}},
            {"id": "writer", "sha256": wh, "permissions": {"docs": "write"}, "quota": {"max_vectors": 1}}]}))
        with Server(binary, GV_KEYS_FILE=keys) as s:
            s.ok("PUT", "/collections/docs", {"dimension": 4}, 201)
            s.ok("PUT", "/collections/other", {"dimension": 4}, 201)
            row, query = {"data": [1, 2, 3, 4]}, {"query": [1, 2, 3, 4]}
            s.ok("POST", "/collections/docs/vectors", row, 401, key=None)
            s.ok("POST", "/collections/docs/vectors", row, 401, key="0" * 64)
            s.ok("POST", "/collections/docs/vectors", row, 403, key=r)
            s.ok("POST", "/collections/docs/vectors", row, 201, key=w)
            s.ok("POST", "/collections/docs/vectors", row, 429, key=w)
            s.ok("POST", "/collections/docs/search", query, 200, key=r)
            s.ok("POST", "/collections/other/search", query, 403, key=r)
            s.ok("POST", "/search", query, 403, key=r)
            s.ok("DELETE", "/collections/docs", None, 403, key=w)
            assert s.ok("GET", "/collections", key=r)["count"] == 1
        pathlib.Path(keys).write_text("{}")
        try:
            Server(binary, GV_KEYS_FILE=keys)
        except AssertionError as e:
            assert "GV_KEYS_FILE" in str(e), e
        else:
            raise AssertionError("a bad keys file was accepted")


@test
def backups_go_to_their_directory(binary):
    with tempfile.TemporaryDirectory() as d, Server(binary, GV_BACKUP_DIR=d) as s:
        s.ok("PUT", "/collections/docs", {"dimension": 4}, 201)
        s.ok("POST", "/collections/docs/vectors", {"data": [1, 2, 3, 4]}, 201)
        job = s.ok("POST", "/collections/docs/backup", {"name": "one"}, 202)
        assert job["status_url"].startswith("/collections/docs/jobs/"), job
        until(lambda: s.ok("GET", job["status_url"])["status"] == "succeeded", 10, "the backup")
        assert os.listdir(d) == ["docs-one.gvbak"], os.listdir(d)
        s.ok("GET", f"/jobs/{job['job_id']}", status=404)
        s.ok("POST", "/collections/docs/backup", {"name": "one"}, 409)


@test
def clients_that_misbehave_do_no_harm(binary):
    with Server(binary, GV_MAX_BODY_BYTES="4096") as s:
        s.ok("POST", "/vectors", {"data": [1, 2, 3, 4], "metadata": {"a": "x" * 9000}}, 413)
        assert s.call("POST", "/vectors", raw="{")[0] == 400
        assert s.call("POST", "/vectors", raw="[" * 4000)[0] == 400
        assert s.call("PATCH", "/vectors")[0] in (403, 405)
        assert s.call("GET", "/" + "a" * 3000)[0] == 404
        with socket.create_connection(("127.0.0.1", s.port)) as c:
            c.sendall(b"POST /vectors HTTP/1.1\r\nHost: x\r\nX-API-Key: " + KEY.encode() +
                      b"\r\nContent-Length: 100\r\n\r\n{")
        s.ok("GET", "/health/details")


def main():
    binary = os.path.abspath(sys.argv[1])
    wanted = sys.argv[2:]
    tests = [t for t in TESTS if not wanted or t.__name__ in wanted]
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for t, f in [(t, pool.submit(t, binary)) for t in tests]:
            try:
                f.result()
                print("  OK  ", t.__name__)
            except Exception as e:
                failed += 1
                print("  FAIL", t.__name__, "-", type(e).__name__, e)
    print(f"{len(tests) - failed}/{len(tests)} server tests passed")
    return 1 if failed or not tests else 0


if __name__ == "__main__":
    sys.exit(main())
