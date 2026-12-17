"""离线报告只用求解器给出的位姿和统计，不读取图像或 ROS。"""
from copy import deepcopy
from html.parser import HTMLParser
import unittest

from common_report import render


def sample_report():
    # 两目可以有相同时间戳。两版也故意使用不同排列。
    sites = {}
    pair_keys = ("head_repeatability", "head_right_vs_head", "left_vs_head",
                 "right_vs_head", "right_vs_left", "left_repeatability", "right_repeatability")
    for s, site in enumerate(("left", "center", "right")):
        data = sites[site] = {"poses": {}, "metrics": {}}
        for mode in ("rigid", "joint"):
            frames = []
            for camera in ("head", "head_right", "left", "right"):
                frames.append(dict(camera=camera, index=1,
                                   image=f"{s}000.png" if camera.startswith("head") else f"{s}{camera}.png",
                                   xyz_mm=[371, 150, -287], delta_mm=[0, 0, 0],
                                   mm=0, deg=0, outside_training=None, pnp_rms_px=.234,
                                   arm_ms=None, torso_ms=.07))
            # 左腕平移超限或恰在临界值。右腕仅角度超限，二维投影仍在圈内。
            distance = 5.001 if mode == "rigid" else 5.
            frames[2].update(delta_mm=[distance, 0, 0], mm=distance, deg=.5,
                             outside_training=True, arm_ms=.01)
            frames[3].update(delta_mm=[0, 0, 3], mm=3., deg=.6789, outside_training=False, arm_ms=.01)
            data["poses"][mode] = frames if mode == "rigid" else frames[::-1]
            metrics = data["metrics"][mode] = {}
            for key, frame in zip(pair_keys, frames + [frames[3], frames[2], frames[3]]):
                error = {"mm": frame["mm"], "deg": frame["deg"]}
                good = error["mm"] <= 5 and error["deg"] <= .5
                metrics[key] = dict(count=1, passed_count=int(good), passed=good,
                                    median=error, max=error, p95=error, by_image={frame["image"]: error})
    overall = deepcopy(sites["left"]["metrics"])
    for mode, metrics in overall.items():
        for key, stats in metrics.items():
            stats["count"] *= len(sites)
            stats["passed_count"] *= len(sites)
            camera = key.split("_vs_")[0].removesuffix("_repeatability")
            stats["by_image"] = {
                f"{site}/{camera}/{name}": error
                for site, data in sites.items()
                for name, error in data["metrics"][mode][key]["by_image"].items()
            }
    return dict(limits={"mm": 5., "deg": .5}, frame="torso_link4", pack_sha256="f"*64,
                overall=overall, sites=sites)


class Elements(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.tags = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


class CommonReportTests(unittest.TestCase):
    def test_comparison_is_offline_and_relative(self):
        report = sample_report()
        original = deepcopy(report)
        html = render(report)
        self.assertEqual(report, original)
        for label in ("torso_link4", "绝对精度", "rigid", "joint", "左侧", "中央", "右侧",
                      "右腕对左腕", "重复性", "P95", "最大", "5.001", "0.6789", "超出训练范围",
                      "3 / 3", "f"*64):
            self.assertIn(label, html)
        self.assertNotIn("https://", html)
        self.assertNotIn("http://", html)

    def test_each_point_locates_its_frame_across_versions(self):
        html = render(sample_report())
        tags = Elements(html).tags
        self.assertEqual(len([t for t, _ in tags if t == "svg"]), 6)
        for axes in ("XY", "XZ", "YZ"):
            self.assertIn(f'data-plane="{axes}"', html)
        links = [a["href"] for t, a in tags if t == "a" and "data-xyz" in a]
        rows = [a["id"] for t, a in tags if t == "tr" and a.get("id", "").startswith("frame-")]
        self.assertEqual(len(set(rows)), 12)
        self.assertCountEqual(links, ["#" + row for row in rows] * 2)
        self.assertEqual(html.count('data-status="fail"'), 9)
        self.assertEqual(html.count('data-status="pass"'), 15)

    def test_worst_images_link_to_specific_site_camera_and_frame(self):
        report = sample_report()
        values = report["overall"]["joint"]["head_right_vs_head"]["by_image"]
        values["right/head_right/2000.png"] = {"mm": 13., "deg": 0.01}
        values["center/head_right/1000.png"] = {"mm": 12., "deg": 0.02}
        tags = Elements(render(report)).tags
        lookup = {a["title"]: a["href"] for t, a in tags if t == "a" and "title" in a}
        self.assertEqual(lookup["right/head_right/2000.png"], "#frame-right-1")
        self.assertEqual(lookup["center/head_right/1000.png"], "#frame-center-1")

    def test_escapes_data_and_rejects_incompatible_frame_sets(self):
        report = sample_report()
        report["pack_sha256"] = '<img src="invalid">'
        for rows in report["sites"]["left"]["poses"].values():
            for row in rows:
                if row["camera"] == "left":
                    row["image"] = "</title><script>bad()</script>"
        html = render(report)
        self.assertIn("&lt;img", html)
        self.assertIn("&lt;/title&gt;", html)
        self.assertNotIn("<script>bad()", html)
        report["sites"]["left"]["poses"]["joint"].pop()
        with self.assertRaisesRegex(ValueError, "帧"):
            render(report)
