"""只在临时目录构造样本，测试归档清单。"""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import local_inventory_g1 as inv


class InventoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "测试 归档"
        self.payload = self.root / "子目录" / "数据 1.pt"
        self.payload.parent.mkdir(parents=True)
        self.payload.write_bytes(b"abc")
        self.manifest = self.root / inv.MANIFEST

    def test_cli_and_format(self):
        (self.root / ".hidden").touch()
        for action in ("create", "verify"):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(inv.main([action, str(self.root)]), 0)
            self.assertIn("2 个文件，3 字节", output.getvalue())
        expected = (hashlib.sha256(b"").hexdigest() + "  .hidden\n"
                    + hashlib.sha256(b"abc").hexdigest() + "  子目录/数据 1.pt\n")
        self.assertEqual(self.manifest.read_bytes(), expected.encode("utf8"))
        with self.assertRaises(FileExistsError):
            inv.inventory(self.root, False)
        self.assertEqual(self.manifest.read_bytes(), expected.encode("utf8"))

    def test_missing_extra_changed(self):
        inv.inventory(self.root, False)
        self.payload.write_bytes(b"def")
        with self.assertRaisesRegex(ValueError, "内容变化"):
            inv.inventory(self.root, True)
        self.payload.unlink()
        (self.root / "新文件").touch()
        with self.assertRaisesRegex(ValueError, "缺少 1 .+额外 1"):
            inv.inventory(self.root, True)

    def test_unsafe_records(self):
        digest = hashlib.sha256(b"abc").hexdigest()
        for name in ("../file", "a/../b", "./a", "a//b", "/tmp/file", r"c:\tmp",
                     "C:/tmp", "C:file", r"\\host\path", inv.MANIFEST, "x.partial"):
            self.manifest.write_bytes(f"{digest}  {name}\n".encode("utf8"))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "无效|未完成"):
                inv.inventory(self.root, True)
        self.manifest.write_bytes((f"{digest}  子目录/数据 1.pt\n" * 2).encode("utf8"))
        with self.assertRaisesRegex(ValueError, "重复"):
            inv.inventory(self.root, True)
        self.manifest.write_bytes(b"broken\n")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(inv.main(["verify", str(self.root)]), 1)

    def test_partial(self):
        (self.root / "视频.mp4.partial").touch()
        with self.assertRaisesRegex(ValueError, "未完成"):
            inv.inventory(self.root, False)
        self.assertFalse(self.manifest.exists())

    def test_hardlink(self):
        os.link(self.payload, self.root / "另一份")
        with patch.object(inv, "digest_file", wraps=inv.digest_file) as digest:
            self.assertEqual(inv.inventory(self.root, False), (2, 6))
            if self.payload.stat().st_ino:
                self.assertEqual(digest.call_count, 1)
        self.assertEqual(inv.inventory(self.root, True), (2, 6))

    def test_symlink(self):
        link = self.root / "目录链接"
        try:
            link.symlink_to(self.payload.parent, target_is_directory=True)
        except (NotImplementedError, OSError):
            # 无建链权限的 Windows 仍检查 lstat 的两种拒绝分支。
            for data in (SimpleNamespace(st_mode=stat.S_IFLNK),
                         SimpleNamespace(st_mode=stat.S_IFDIR,
                                         st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)):
                with patch.object(Path, "lstat", return_value=data), self.assertRaisesRegex(
                        ValueError, "符号链接"):
                    inv.inspect_path(link)
            return
        with self.assertRaisesRegex(ValueError, "符号链接"):
            inv.inventory(self.root, False)
        link.unlink()
        self.manifest.symlink_to(self.payload)
        with self.assertRaisesRegex(ValueError, "符号链接"):
            inv.inventory(self.root, True)

    def test_change_during_hashing(self):
        original = inv.digest_file

        def changed(path, stamp):
            digest = original(path, stamp)
            path.write_bytes(b"changed")
            return digest

        with patch.object(inv, "digest_file", side_effect=changed), self.assertRaisesRegex(
                ValueError, "发生变化"):
            inv.inventory(self.root, False)
        self.assertFalse(self.manifest.exists())


if __name__ == "__main__":
    unittest.main()
