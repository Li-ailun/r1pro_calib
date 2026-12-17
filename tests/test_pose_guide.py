"""只检查姿态序列和内存中的提示栏，不加载 ROS 或打开窗口。"""
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

import pose_guide as guide


class SequenceTests(unittest.TestCase):
    def test_wrist_sequences_json_progress_and_extras(self):
        keys = guide.current("train", 0).keys()
        for split, sizes in (("train", [4, 8, 4, 4, 4, 6]), ("valid", [2] * 5)):
            saved = 0
            instructions = set()
            for group, count in enumerate(sizes, 1):
                for index in range(1, count + 1):
                    step = guide.current(split, saved, wrist=True)
                    self.assertEqual(step.keys(), keys)
                    self.assertEqual(step, json.loads(json.dumps(step, allow_nan=False)))
                    self.assertEqual((step["split"], step["number"], step["total"], step["extra"]),
                                     (split, saved + 1, sum(sizes), False))
                    self.assertEqual((step["group"], step["groups"], step["index"], step["count"]),
                                     (group, len(sizes), index, count))
                    prompt = guide.format_prompt(split, saved, wrist=True)
                    for part in (step["title"], step["instruction"], step["note"], "GP200",
                                 f"{saved+1:02d}/{sum(sizes)} 张", f"已保存 {saved} 张"):
                        self.assertIn(part, prompt)
                    for wrong in ("左右目", "两目", "双目", " 对", "GP600"):
                        self.assertNotIn(wrong, prompt)
                    instructions.add(step["instruction"])
                    saved += 1
            self.assertEqual(len(instructions), sum(sizes))
            for extra in (1, 3):
                last = saved + extra - 1
                self.assertTrue(guide.current(split, last, wrist=True)["extra"])
                prompt = guide.format_prompt(split, last, wrist=True)
                self.assertIn(f"补拍第 {extra} 张", prompt)
                self.assertIn("已完成", prompt)
                self.assertIn("Q 退出", prompt)
        self.assertFalse(guide.current("train", 30)["extra"])

    def test_wrist_gp200_distance_and_tilt_order(self):
        steps = [guide.current("train", n, wrist=True) for n in range(30)]
        poses = [item["instruction"] for item in steps]
        self.assertIn("30 cm", poses[0])
        self.assertIn("25–35 cm", steps[0]["note"])
        self.assertIn("近", poses[1])
        self.assertIn("70%–80%", poses[2])
        self.assertIn("远", poses[3])
        for i, edge in enumerate("左右上下"):
            for j, distance in enumerate("近中"):
                self.assertIn(edge, poses[4 + 2*i + j])
                self.assertIn(distance + "距离", poses[4 + 2*i + j])
            for j, angle in enumerate((15, 30)):
                self.assertIn(edge + "边", poses[16 + 2*i + j])
                self.assertIn(f"{angle}°", poses[16 + 2*i + j])
        for i, corner in enumerate(("左上", "右上", "左下", "右下")):
            self.assertIn(corner, poses[12+i])
            self.assertIn(corner, poses[24+i])
        self.assertIn("近距离", poses[28])
        self.assertIn("顺时针", poses[28])
        self.assertIn("远距离", poses[29])
        self.assertIn("逆时针", poses[29])

    def test_all_group_boundaries_and_json(self):
        for split, sizes in (("train", [5, 8, 4, 6, 6, 6]), ("valid", [2] * 5)):
            saved = 0
            for group, count in enumerate(sizes, 1):
                for index in range(1, count + 1):
                    step = guide.current(split, saved)
                    self.assertEqual(step, json.loads(json.dumps(step, allow_nan=False)))
                    self.assertEqual((step["split"], step["number"], step["total"], step["extra"]),
                                     (split, saved + 1, sum(sizes), False))
                    self.assertEqual((step["group"], step["groups"], step["index"], step["count"]),
                                     (group, len(sizes), index, count))
                    prompt = guide.format_prompt(split, saved)
                    for field in ("title", "instruction", "note"):
                        self.assertTrue(step[field])
                        self.assertIn(step[field], prompt)
                    for part in (f"{saved+1:02d}/{sum(sizes)}", f"{group}/{len(sizes)}", f"{index}/{count}"):
                        self.assertIn(part, prompt)
                    saved += 1

    def test_train_instructions_in_order(self):
        steps = [guide.current("train", n) for n in range(35)]
        instructions = [item["instruction"] for item in steps]
        for i, distance in enumerate((80, 10, 20, 15, 30)):
            self.assertIn(f"{distance} cm", instructions[i])
            if i:
                self.assertIn("01", instructions[i])
                self.assertIn("近" if i <= 2 else "远", instructions[i])
        self.assertIn("70%–80%", steps[0]["note"])
        for i, direction in enumerate("左右上下"):
            for distance, word in enumerate(("近", "中")):
                instruction = instructions[5 + i * 2 + distance]
                self.assertIn(direction, instruction)
                self.assertIn(word + "距离", instruction)
            for j, angle in enumerate((15, 25, 35)):
                k = 17 + i * 3 + j
                self.assertIn(direction + "边", instructions[k])
                self.assertIn(f"{angle}°", instructions[k])
                self.assertIn("0°", steps[k]["note"])
        for i, corner in enumerate(("左上", "右上", "左下", "右下")):
            self.assertIn(corner, instructions[13+i])
            self.assertIn(corner, instructions[29+i])
            self.assertIn("白边", steps[13+i]["note"])
        for i, (distance, roll) in enumerate((("近", "顺时针"), ("远", "逆时针"))):
            self.assertIn(distance, instructions[33+i])
            self.assertIn(roll, instructions[33+i])
            self.assertIn("15°–25°", steps[33+i]["note"])

    def test_independent_validation_beyond_goal_and_invalid_input(self):
        valid = [guide.current("valid", i) for i in range(10)]
        self.assertEqual(len(set(item["instruction"] for item in valid)), 10)
        for group, title in enumerate(("近", "中", "远", "边缘", "抓取")):
            self.assertIn(title, valid[2 * group]["title"])
        for split, total in (("train", 35), ("valid", 10)):
            for offset in (0, 4):
                item = guide.current(split, total + offset)
                self.assertTrue(item["extra"])
                self.assertEqual(item["number"], total + offset + 1)
                self.assertEqual(item["split"], split)
                prompt = guide.format_prompt(split, total + offset)
                self.assertIn("已完成", prompt)
                self.assertIn("补拍", prompt)
        for split, count in (("test", 1), ("train", -1), ("valid", 1.2)):
            with self.assertRaises(ValueError):
                guide.current(split, count)


class PanelTests(unittest.TestCase):
    def test_wrist_width_and_separate_render_cache(self):
        for font in (guide.FONT_PATH, "/nonexistent/empty.ttc"):
            with patch.object(guide, "FONT_PATH", font):
                wrist = guide.panel("valid", 1, "", 1152, wrist=True)
                stereo = guide.panel("valid", 1, "", 1152)
                self.assertEqual(wrist.shape[1:], (1152, 3))
                self.assertEqual(wrist.dtype, np.uint8)
                self.assertGreater(wrist.std(), 5)
                self.assertFalse(np.array_equal(wrist, stereo))

    def test_ready_wait_progress_and_fallback(self):
        ready = guide.panel("train", 0, "")
        waiting = guide.panel("train", 0, "棋盘仍在移动，请停稳再拍")
        self.assertEqual(ready.shape, waiting.shape)
        self.assertEqual(ready.shape[1:], (1440, 3))
        self.assertTrue(160 <= ready.shape[0] <= 200)
        self.assertEqual(ready.dtype, np.uint8)
        self.assertFalse(np.array_equal(ready, waiting))
        self.assertFalse(np.array_equal(ready[-30:], guide.panel("train", 35, "")[-30:]))
        with patch.object(guide, "FONT_PATH", "/nonexistent/empty.ttc"):
            simple = guide.panel("valid", 13, "等待同步图像", width=960)
        self.assertEqual(simple.shape[1:], (960, 3))
        self.assertGreater(simple.std(), 5)
        with patch.dict(sys.modules, {"PIL": None}):
            no_pillow = guide.panel("valid", 5, "未检测到棋盘")
        self.assertEqual(no_pillow.shape, ready.shape)
        self.assertGreater(no_pillow.std(), 5)
