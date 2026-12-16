"""仅在临时目录生成微型 NPY 和 NPZ 样本。"""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np

import restore_npz_g1 as tool


def put(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")


def fixture(**arrays):
    # 用 np.savez 独立生成样本，并将中央目录的创建系统设为 Linux。
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    raw = bytearray(buf.getvalue())
    with zipfile.ZipFile(buf) as z:
        pos = z.start_dir
        for record in z.infolist():
            assert raw[pos:pos+4] == b"PK\x01\x02"
            raw[pos+5] = 3
            pos += 46 + len(record.filename) + len(record.extra) + len(record.comment)
    return bytes(raw)


class RestoreTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "归档"
        self.out = self.root.parent / "还原 动作.zip"
        self.packed = self.root / "data/bones_seed/packed_final"
        self.index = self.root / "inventory"
        self.excluded = self.root / "data/processing/excluded.zip"
        for folder in (self.packed, self.index, self.excluded.parent):
            folder.mkdir(parents=True)
        motions = ["起跳", "步行 1"]
        names = [m + ".npz" for m in motions]
        joints = [f"joint{i}" for i in range(29)]
        put(self.packed / "motion_names.json", motions)
        put(self.packed / "joint_names.json", joints)
        put(self.index / "final-npz-names.json", names)
        np.save(self.packed / "motion_ends.npy", [3, 7])
        fields = {}
        for k, width in zip(tool.FIELDS, (29, 29, 3, 4, 3, 3), strict=True):
            fields[k] = np.arange(7 * width, dtype=np.float32).reshape(7, width)
            np.save(self.packed / (k + ".npy"), fields[k])
        self.expected = {
            name: fixture(fps=np.array([50.0]), joint_names=np.array(joints),
                          **{k: v[lo:hi] for k, v in fields.items()})
            for name, lo, hi in zip(names, (0, 3), (3, 7), strict=True)}
        self.expected["剔除.npz"] = fixture(x=np.array([5]))
        with zipfile.ZipFile(self.excluded, "w") as z:
            z.writestr("剔除.npz", self.expected["剔除.npz"])
        self.meta = {k: [len(v), hashlib.sha256(v).hexdigest()] for k, v in self.expected.items()}
        put(self.index / "npz.json", self.meta)

    def test_verify_only_and_export(self):
        before = set(self.root.parent.rglob("*"))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(tool.main([str(self.root), "--verify"]), 0)
            self.assertEqual(before, set(self.root.parent.rglob("*")))
            self.assertEqual(tool.main([str(self.root), "--output", str(self.out)]), 0)
        with zipfile.ZipFile(self.out) as z:
            self.assertEqual(z.namelist(), ["起跳.npz", "步行 1.npz"])
            for entry in z.infolist():
                self.assertEqual(entry.compress_type, zipfile.ZIP_STORED)
                self.assertEqual(z.read(entry), self.expected[entry.filename])

    def test_protect_paths(self):
        with self.assertRaises(ValueError):
            tool.restore(self.root, self.root / "inside.zip")
        self.out.write_bytes(b"prior")
        with self.assertRaises(FileExistsError):
            tool.restore(self.root, self.out)
        self.assertEqual(self.out.read_bytes(), b"prior")

    def test_corrupt_final_and_excluded(self):
        for key in ("步行 1.npz", "剔除.npz"):
            put(self.index / "npz.json", {**self.meta, key: [self.meta[key][0], "0" * 64]})
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                tool.restore(self.root, self.out)
            self.assertFalse(self.out.exists())

    def test_excluded_set(self):
        with zipfile.ZipFile(self.excluded, "a") as z:
            z.writestr("额外.npz", b"extra")
        with self.assertRaisesRegex(ValueError, "差集"):
            tool.restore(self.root)

    def test_order_and_offsets(self):
        np.save(self.packed / "motion_ends.npy", [7, 7])
        with self.assertRaisesRegex(ValueError, "偏移"):
            tool.restore(self.root)
        put(self.index / "final-npz-names.json", ["步行 1.npz", "起跳.npz"])
        with self.assertRaisesRegex(ValueError, "顺序"):
            tool.restore(self.root)


if __name__ == "__main__":
    unittest.main()
