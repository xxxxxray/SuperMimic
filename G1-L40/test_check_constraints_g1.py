"""只用合成的进度日志和分数，无需仿真和训练。"""
import unittest

from check_constraints_g1 import BATCH, CLIPS, difference, warning_batches


class Tests(unittest.TestCase):
    def setUp(self):
        self.lines = [f"[eval] {min(i, CLIPS)}/{CLIPS} clips" for i in range(BATCH, CLIPS + BATCH, BATCH)]

    def test_positions(self):
        warn = "nefc overflow - please increase njmax beyond 250"
        self.lines.insert(-1, warn)
        self.lines.insert(1, warn)
        self.lines.insert(1, warn)
        self.lines.append(warn)  # 评分后的视频不参与
        self.assertEqual(warning_batches([warn] + self.lines), {0: 1, BATCH: 2, CLIPS - 7: 1})

    def test_incomplete(self):
        for rows in (self.lines[:-1], self.lines[1:], self.lines + self.lines):
            with self.assertRaises(ValueError):
                warning_batches(rows)

    def test_no_overflow(self):
        self.assertFalse(warning_batches(["m.opt.warn_overflow"] + self.lines))

    def test_change(self):
        x = dict(clip="a", frames=15, failed=False, normalized_return=.75)
        y = dict(x, failed=True, normalized_return=.25)
        delta = difference([x], [y])
        self.assertEqual(delta, dict(changed=["a"], mean_abs=.5, max_abs=.5))
        for bad in [[], [dict(y, frames=5)], [dict(y, clip="b")]]:
            with self.assertRaises(ValueError):
                difference([x], bad)


if __name__ == "__main__":
    unittest.main()
