"""Offline dashboard tests. Only synthetic metadata and fake MP4 bytes are used."""
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dashboard
import resources_g1 as resources


class ResourceTests(unittest.TestCase):
    def test_quota(self):
        with patch.object(resources, "Path") as path, patch.object(resources, "_previous_quota", None), \
                patch.object(resources.time, "monotonic", side_effect=[1, 3]):
            path.return_value.read_text.side_effect = [
                "5600000 100000", "usage_usec 1", "5600000 100000", "usage_usec 56000001",
                str(480 * 2**30), str(15 * 2**30)]
            self.assertEqual(resources._cpu(), {})
            self.assertEqual(resources._cpu()["cpu_percent"], 50)
            self.assertEqual(resources._ram(), {"ram_total_gib": 480, "ram_gib": 15, "ram_percent": 3.12})

    def test_mounts_and_missing_system_disk(self):
        size = 2**30
        usage = [SimpleNamespace(total=50*size, used=30*size, free=19*size),
                 PermissionError(), SimpleNamespace(total=240*size, used=60*size, free=180*size)]
        with patch("resources_g1.shutil.disk_usage", side_effect=usage) as disk, \
                patch("resources_g1.os") as system:
            system.name = "posix"
            data = resources._disk()
        self.assertEqual(disk.call_args_list[-1].args, ("/dev/shm",))
        self.assertEqual((data["disk_used_gib"], data["disk_free_gib"], data["disk_percent"]), (30, 19, 60))
        self.assertEqual((data["shm_total_gib"], data["shm_percent"]), (240, 25))
        self.assertNotIn("root_disk_percent", data)

    def test_gpus_keep_physical_ids_and_skip_missing_values(self):
        csv = "3, 50, 2048, 46080, 55, 199.42\n0, 0, 512, 46080, N/A, [Not Supported]\n"
        with patch.object(resources.subprocess, "run") as call:
            call.return_value.stdout = csv
            counters = resources._gpus()
        self.assertEqual(counters["gpu3_util"], 50)
        self.assertEqual(counters["gpu3_mem_gib"], 2)
        self.assertEqual(counters["gpu3_mem_percent"], 4.44)
        self.assertEqual(counters["gpu0_total_gib"], 45)
        self.assertEqual(counters["gpu0_mem_gib"], 0.5)
        self.assertNotIn("gpu0_temp_c", counters)
        self.assertNotIn("gpu0_power_w", counters)
        self.assertNotIn("gpu1_util", counters)

    def test_cpu_and_ram(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "proc"
            with patch.object(resources, "Path", return_value=path), \
                    patch.object(resources, "_previous_cpu", None):
                path.write_text("cpu 20 0 20 10 10 0 0 0 5 0\n")
                self.assertEqual(resources._cpu(), {})
                path.write_text("cpu 30 0 40 20 20 0 0 0 10 0\n")
                self.assertEqual(resources._cpu()["cpu_percent"], 60)
                path.write_text("MemTotal: 2097152 kB\nMemAvailable: 524288 kB\n")
                self.assertEqual(resources._ram(), {"ram_total_gib": 2, "ram_gib": 1.5, "ram_percent": 75})

    def test_refresh_and_partial_failure(self):
        with patch.multiple(resources, _expires=0, _cached={}), \
                patch.object(resources.time, "monotonic") as clock, \
                patch.object(resources, "_cpu", side_effect=FileNotFoundError), \
                patch.object(resources, "_ram", return_value={"ram_gib": 42}), \
                patch.object(resources, "_disk", return_value={}), \
                patch.object(resources, "_gpus", side_effect=subprocess.TimeoutExpired("gpu", 2)) as gpu:
            clock.return_value = 1
            resources.sample().clear()
            clock.return_value = 10
            self.assertEqual(resources.sample(), {"ram_gib": 42})
            self.assertEqual(gpu.call_count, 1)
            clock.return_value = 11
            resources.sample()
            self.assertEqual(gpu.call_count, 2)


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "logs"
        self.run = self.root / "SuperMimic-GenCoord-G1" / "demo"
        self.run.mkdir(parents=True)
        self.log = self.run / "metrics.jsonl"
        self.log.write_text(json.dumps(dict(robot="G1", step=100, success_rate=84,
                                            gpu3_util=50, gpu3_mem_gib=24, progress=10,
                                            lr=2e-4, unrelated="do not show")) + "\n")

    def test_log_filters_and_tail(self):
        with self.log.open("a") as f:
            for i in range(101, 2500):
                f.write(json.dumps(dict(robot="G1", step=i, fps=None, wm_loss=float("nan"))) + "\n")
            f.write('{"robot":"other","step":9}\n{')
        rows = dashboard.scan(self.root)[0][0]
        self.assertEqual(rows["count"], 2400)
        self.assertEqual(rows["rows"][-1], {"step": 2499})
        self.assertLess(len(rows["rows"]), 2400)
        first = rows["rows"][0]
        self.assertEqual(first["gpu3_util"], 50)
        self.assertEqual(first["success_rate"], 84)
        self.assertNotIn("unrelated", first)

    def test_eval_checkpoints_and_video_types(self):
        folder = self.run / "evaluations" / "e1"
        folder.mkdir(parents=True)
        digest = "a" * 64
        summary = dict(evaluation_id="e1", dataset_sha256=digest, split="full", mode="clean",
                       step=100, best=True, training_list_checked=True, success_rate=0.84,
                       clips=50, failed=8, normalized_return=0.65, secret="never published")
        for key in ("summary.json", "snapshot.pt", "clip.mp4", "replay.mp4", "unknown.mp4"):
            (folder / key).write_text(json.dumps(summary))
        (self.run / "best").mkdir()
        (self.run / "best" / (digest + ".json")).write_text(json.dumps(summary))
        (self.run / "videos").mkdir()
        (self.run / "videos" / "G1_it0000100.mp4").write_bytes(b"video")
        (self.run / "snapshots").mkdir()
        (self.run / "snapshots" / "it0000100.pt").write_bytes(b"not a model")
        runs, videos = dashboard.scan(self.root)
        report = runs[0]["evaluations"][0]
        self.assertTrue(report["current_best"])
        self.assertNotIn("secret", report)
        self.assertEqual(report["success_rate"], 84)
        self.assertEqual(len(videos), 3)
        self.assertEqual([v["kind"] for v in report["videos"]], ["evaluation", "replay"])
        self.assertEqual(runs[0]["clips"][0]["kind"], "training")
        self.assertEqual({p["step"] for p in runs[0]["checkpoints"]}, {100})
        self.assertIn("当前最佳", [p["kind"] for p in runs[0]["checkpoints"]])

    def test_resource_history_and_unverified_evaluations(self):
        row = dict(robot="G1", step=40001, stage=4, global_fps=22000, overall_progress=66.67,
                   shm_percent=65, root_disk_used_gib=8, disk_percent=55, ram_percent=38,
                   gpu2_mem_percent=80, gpu3_peak_gib=36.5)
        self.log.write_text(json.dumps(row))
        for key, split, mode, checked in (("one", "full", "clean", False),
                                          ("two", "sample", "clean", True),
                                          ("three", "full", "push", True)):
            folder = self.run / "evaluations" / key
            folder.mkdir(parents=True)
            (folder / "summary.json").write_text(json.dumps(dict(
                split=split, mode=mode, step=40000, dataset_sha256="a"*64, best=True,
                training_list_checked=checked, normalized_return=.99)))
        item = dashboard.scan(self.root)[0][0]
        row.pop("robot")
        self.assertEqual(item["rows"], [row])
        self.assertEqual(len(item["evaluations"]), 3)
        self.assertFalse(any(e["verified"] or e["best"] or e["current_best"] for e in item["evaluations"]))

    def test_recovery_only_reads_configured_roots(self):
        base = self.root.parent / "state"
        state = base / self.run.name / "it0000100"
        state.mkdir(parents=True)
        pointer = self.run / "recovery.json"
        pointer.write_text(json.dumps(dict(iteration=100, path=str(state))))
        files = {"shared.pt": {"size": 4}, "rank-0.pt": {"size": 4}}
        (state / "manifest.json").write_text(json.dumps(
            dict(format="supermimic-g1-a6ae3e2-v2", iteration=100,
                 run=str(self.run), files=files)))
        for file in files:
            (state / file).write_bytes(b"data")
        with patch.dict(os.environ, STATE_DIR=str(base)):
            state_info = dashboard.scan(self.root)[0][0]["recovery"]
            self.assertEqual(state_info["size"], 8)
            self.assertNotIn(str(state), json.dumps(state_info))
            (state / "rank-0.pt").write_bytes(b"short")
            self.assertNotIn("size", dashboard.scan(self.root)[0][0]["recovery"])
        with patch.dict(os.environ, STATE_DIR=str(self.root)):
            self.assertIn("仅有索引", dashboard.scan(self.root)[0][0]["recovery"]["status"])

    def test_missing_or_untrusted_metadata(self):
        bad = self.run / "evaluations" / "bad-result"
        bad.mkdir(parents=True)
        (bad / "summary.json").write_text('{"step":5,"robot":"other","split":"full","mode":"clean"}')
        (bad / "clip.mp4").write_bytes(b"video")
        (self.run / "latest.json").write_text('{"iteration":1')
        runs, videos = dashboard.scan(self.root)
        self.assertEqual(runs[0]["evaluations"], [])
        self.assertFalse(videos)
        self.log.write_text('{"step":1,"robot":"other"}')
        self.assertEqual(dashboard.scan(self.root)[0], [])

    def test_local_http(self):
        class Quiet(dashboard.Dashboard):
            def log_message(self, *args):
                pass

        with dashboard.ThreadingHTTPServer(("127.0.0.1", 0), Quiet) as server:
            server.root, server.videos = self.root, {}
            (self.root / "previews").mkdir()
            (self.root / "previews" / "G1.mp4").write_bytes(b"0123456789")
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def request(url, status=200, method="GET", headers=None):
                    with closing(http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)) as conn:
                        conn.request(method, url, headers=headers or {})
                        response = conn.getresponse()
                        self.assertEqual(response.status, status)
                        return response.read()

                with patch.object(dashboard, "sample", return_value={"cpu_percent": 75}):
                    self.assertEqual(json.loads(request("/api/resources")), {"cpu_percent": 75})
                page = request("/").decode()
                self.assertEqual(page.count('<li data-round='), 4)
                self.assertIn("60,000 轮", page)
                self.assertIn("评估是否接近 SONIC", page)
                self.assertEqual(json.loads(request("/api/runs"))[0]["name"], "demo")
                self.assertEqual(json.loads(request("/api/previews")), ["G1"])
                self.assertEqual(request("/previews/G1.mp4", 206, headers={"Range": "bytes=2-4"}), b"234")
                request("/previews/G1.mp4", 416, headers={"Range": "bytes=40-"})
                request("/video/../../metrics.jsonl", 404)
                request("/api/runs", 403, headers={"Host": "other.invalid"})
                request("/api/runs", 501, method="POST")
            finally:
                server.shutdown()
                thread.join()

    @unittest.skipUnless(shutil.which("node"), "Node is optional for the syntax check")
    def test_client_syntax(self):
        js = dashboard.PAGE.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "--check"], input=js.encode(), check=True)
        # Minimal DOM for the two displays. No browser or network requests.
        prefix = """
const assert=require('node:assert/strict');
function element(){return {children:[],style:{},replaceChildren(){this.children=[]},
   append(x){this.children.push(x)}}}
const elements={};
const document={createElement:element,querySelector(k){return elements[k]??=element()}};
"""
        checks = """
hardware({gpu3_temp_c:50,shm_percent:25,shm_used_gib:60,shm_total_gib:240});
assert.equal($('#devices').children.length,4);
assert.ok(JSON.stringify($('#host')).includes('25%'));
assert.ok(JSON.stringify($('#devices')).includes('温度 50'));
assert.ok($('#hostInfo').textContent.includes('0、1、2'));
scores([]);
assert.ok(JSON.stringify($('#scores')).includes('尚无抽样结果'));
scores([{step:40000,split:'full',mode:'clean',verified:true,current_best:true,
         success_rate:99.9807,normalized_return:.94,clips:129514,failed:25}]);
assert.ok(JSON.stringify($('#scores')).includes('99.9807%'));
"""
        subprocess.run(["node"], input=(prefix + js.split("const buttons=")[0] + checks).encode(), check=True)


if __name__ == "__main__":
    unittest.main()
