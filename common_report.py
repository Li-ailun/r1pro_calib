"""四路相机共视验证的单文件 HTML。所有数值来自同一次离线求解。"""
from html import escape
from math import ceil

MODES = ("rigid", "joint")
SITES = {"left": "左侧", "center": "中央", "right": "右侧"}
CAMERAS = {"head": "头部左目", "head_right": "头部右目", "left": "左腕", "right": "右腕"}
PAIRS = {
    "left_vs_head": "左腕对左目", "right_vs_head": "右腕对左目", "right_vs_left": "右腕对左腕",
    "head_right_vs_head": "右目对左目", "head_repeatability": "左目重复性",
    "left_repeatability": "左腕重复性", "right_repeatability": "右腕重复性",
}


def _error(value):
    return f'{value["mm"]:.3f} mm · {value["deg"]:.4f}°'


def _score(stats):
    color = "ok" if stats["passed"] else "bad"
    return f'<b class="score {color}">{stats["passed_count"]} / {stats["count"]}</b>'


def _summary(overall, pair):
    lines = []
    for mode in MODES:
        stats = overall[mode][pair]
        lines.append(f'<div class="line"><strong>{mode}</strong>{_score(stats)}'
                     f'<span>{_error(stats["median"])}</span></div>')
    return (f'<article><h2>{PAIRS[pair]}</h2><div class="line sub"><span>版本</span>'
            f'<span>达标帧</span><span>平移与旋转中位数</span></div>{"".join(lines)}</article>')


def _metrics(metrics):
    lines = []
    for pair, name in PAIRS.items():
        cells = []
        for mode in MODES:
            stats = metrics[mode][pair]
            cells.append(f'<td class="split">{_score(stats)}</td>')
            for field in ("median", "p95", "max"):
                value = stats[field]
                cells.append(f'<td>{value["mm"]:.3f} / {value["deg"]:.4f}</td>')
        lines.append(f'<tr><th>{name}</th>{"".join(cells)}</tr>')
    labels = "<th>达标帧</th><th>中位数</th><th>P95</th><th>最大值</th>"
    return f"""<div class="scroll"><table><thead><tr><th>平移 mm / 旋转 °</th>
    <th colspan="4" class="split">rigid</th><th colspan="4" class="split">joint</th></tr>
    <tr><th>比较项</th>{labels*2}</tr></thead><tbody>{''.join(lines)}</tbody></table></div>"""


def _worst(metrics, links, site=None):
    lines = []
    for key, name in PAIRS.items():
        cells = []
        for mode in MODES:
            values = metrics[mode][key]["by_image"]
            for field, unit in (("mm", " mm"), ("deg", "°")):
                image = max(values, key=lambda k: values[k][field])
                camera = key.split("_vs_")[0].removesuffix("_repeatability")
                path = f"{site}/{camera}/{image}" if site else image
                ref = links.get(path, f'<code>{escape(image)}</code>')
                cells.append(f'<td>{values[image][field]:.{3 if field == "mm" else 4}f}{unit}'
                             f'<br>{ref}</td>')
        lines.append(f'<tr><th>{name}</th>{"".join(cells)}</tr>')
    return f"""<details><summary>定位各项最大偏差帧</summary>
    <div class="scroll"><table><thead><tr><th>比较项</th><th>rigid 平移</th><th>rigid 旋转</th>
    <th>joint 平移</th><th>joint 旋转</th></tr></thead><tbody>{''.join(lines)}</tbody></table></div>
    <p>平移和旋转分别取最大值，可能来自不同帧。并列时列出其中一帧。</p></details>"""


def _same_frames(site, poses):
    """按相机和图像文件配对。左右目可能共享图像时间戳。"""
    def indexed(rows):
        return {(r["camera"], r["image"]): r for r in rows}

    a, b = (indexed(poses[m]) for m in MODES)
    if a.keys() != b.keys() or len(a) != len(poses["rigid"]) or len(b) != len(poses["joint"]):
        raise ValueError(f"{site} 两版图像帧不一致或有重复")
    return [(f"frame-{site}-{i}", row, b[key]) for i, (key, row) in enumerate(a.items())]


def _failed(row, limits):
    return row["mm"] > limits["mm"] or row["deg"] > limits["deg"]


def _vector(values):
    return "　".join(f"{v:+.2f}" for v in values)


def _name(row):
    return f'{CAMERAS[row["camera"]]} {row["index"]:02d}'


def _plot(mode, rows, limits, extent):
    # SVG 原点在绘图中心，正方向向右、向上。每个点仅保存三轴坐标供投影切换。
    scale = 160 / extent
    grid = []
    for i in range(-2, 3):
        x, value = i*80, extent*i/2
        grid.append(f'<path class="{"axis" if i == 0 else "grid"}" d="M{x} -160v320 M-160 {x}h320"/>'
                    f'<text x="{x}" y="181">{value:g}</text><text x="-184" y="{5-x}">{value:g}</text>')
    points = []
    for key, row in rows:
        xyz = [v*scale for v in row["delta_mm"]]
        tip = escape(f'{_name(row)}  {_error(row)}  ·  ΔXYZ  {_vector(row["delta_mm"])} mm  ·  {row["image"]}')
        ring = '<circle class="alert" r="9"/>' if _failed(row, limits) else ""
        points.append(f'<a href="#{key}" class="point {row["camera"]}" data-xyz="{" ".join(map(str, xyz))}" '
                      f'transform="translate({xyz[0]} {-xyz[1]})"><title>{tip}</title>{ring}'
                      '<circle class="dot" r="5.7"/></a>')
    return f"""<figure><figcaption>{mode}<small>mm</small></figcaption>
    <svg viewBox="-217 -198 434 400" aria-label="{mode} 相对左目偏移图">
    {''.join(grid)}<circle class="limit" r="{scale*limits['mm']}"/>
    <text class="horizontal" x="191" y="5">ΔX</text><text class="vertical" y="-173">ΔY</text>
    {''.join(points)}</svg></figure>"""


def _frames(paired, limits):
    lines = []
    for key, a, b in paired:
        cells = []
        for row in (a, b):
            fail = _failed(row, limits)
            status = "fail" if fail else "pass"
            cells.append(f'<td class="split" data-status="{status}"><b>{"超限" if fail else "达标"}'
                         f'　{_error(row)}</b><br>Δ　{_vector(row["delta_mm"])}<br>'
                         f'P　{_vector(row["xyz_mm"])}</td>')
        arm_ms = "—" if a["arm_ms"] is None else f'{a["arm_ms"]:.2f}'
        warning = '<br><span class="warn">超出训练范围</span>' if b["outside_training"] else ""
        lines.append(f'<tr id="{key}"><th><i class="{a["camera"]}"></i>{_name(a)}<br>'
                     f'<code>{escape(a["image"])}</code>{warning}</th><td>{a["pnp_rms_px"]:.3f}</td>'
                     f'<td>{arm_ms} / {a["torso_ms"]:.2f}</td>{"".join(cells)}</tr>')
    return f"""<h3>逐帧核对</h3>
    <p>每帧均与本板位的左目均值比较。Δ 是偏移，P 是棋盘原点位置，均按 X、Y、Z 排列，单位 mm。
    时差指图像与反馈的时间差。超出训练范围的腕部姿态仍计入统计，使用 joint 时请留意。</p>
    <div class="scroll"><table class="frames"><thead><tr><th>相机与图像</th><th>PnP RMS / px</th>
    <th>臂 / 躯干时差 ms</th><th class="split">rigid</th><th class="split">joint</th>
    </tr></thead><tbody>{''.join(lines)}</tbody></table></div>"""


def _site(site, paired, metrics, limits, links):
    mx = max(abs(d) for _, a, b in paired for r in (a, b) for d in r["delta_mm"])
    extent = 2 * ceil(max(mx, limits["mm"])/2)
    plots = "".join(_plot(mode, [(r[0], r[i]) for r in paired], limits, extent)
                    for i, mode in enumerate(MODES, start=1))
    return f"""<section data-site="{site}"><h3>{SITES[site]}板位 · {len(paired)} 张</h3>
    <div class="plots">{plots}</div>
    <h3>本板位统计</h3>{_metrics(metrics)}{_worst(metrics, links, site)}
    {_frames(paired, limits)}</section>"""


def render(report: dict) -> str:
    """生成一个可离线打开的 HTML 文档，不修改输入或重新拟合标定参数。"""
    limits, sites, overall = report["limits"], report["sites"], report["overall"]
    pairs = {s: _same_frames(s, sites[s]["poses"]) for s in SITES if s in sites}
    links = {}
    for site, rows in pairs.items():
        for key, row, _ in rows:
            path = f'{site}/{row["camera"]}/{row["image"]}'
            links[path] = (f'<a href="#{key}" title="{escape(path)}">{SITES[site]} · {_name(row)}<br>'
                           f'<code>{escape(row["image"])}</code></a>')
    count = len(links)
    tabs = "".join(f'<button data-choice="{s}">{title}</button>' for s, title in SITES.items() if s in sites)
    axes = "".join(f'<button data-plane="{p}">{p}</button>' for p in ("XY", "XZ", "YZ"))
    legend = "".join(f'<span><i class="{key}"></i>{name}</span>' for key, name in CAMERAS.items())
    sections = "".join(_site(s, rows, sites[s]["metrics"], limits, links) for s, rows in pairs.items())
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>R1 Pro · 四路相机共视验证</title><style>{_CSS}</style></head>
    <body><header><div class="wrap"><b>R1 PRO　 /　 GP200</b>
    <h1>四路相机共视验证</h1>
    <p>{len(sites)} 个板位　 ·　{count} 张图像　 ·　{escape(report['frame'])}　 ·　
    平移 ≤ {limits['mm']:g} mm　旋转 ≤ {limits['deg']:g}°</p></div></header>
    <main class="wrap"><div class="summary">{_summary(overall, 'left_vs_head')}{_summary(overall, 'right_vs_head')}</div>
    <article><h2>全板位对比</h2>
    <p>rigid 使用原始关节反馈，joint 加入关节偏置与重力矩修正。两版共用内参、头部外参和同一批图像。
    <strong>结果衡量相机间的相对一致性，无法证明抓取点的绝对精度。</strong></p>
    {_metrics(overall)}{_worst(overall, links)}
    <p>各板位单独建立参考。A 对 B 表示 A 的每帧对 B 的板位均值，重复性按各帧对本路均值计算。
    两项同时满足才计入达标帧，按未舍入数值判定。各行复用图像，请勿相加。</p></article>
    <article><div class="controls"><h2>棋盘原点相对左目的偏移</h2><nav>{tabs}</nav><nav>{axes}</nav></div>
    <div class="legend">{legend}<span><i class="limit"></i>平移阈值</span><span><i class="alert"></i>超限</span></div>
    <p>每组两图同尺度，坐标沿躯干系。虚线圈只表示平面内的阈值，红圈依据三维距离或旋转超限标出。
    悬停查看偏移，点击圆点跳转到明细。点位重叠时请以表格为准。</p>{sections}</article>
    <footer>参数包 SHA-256　<code>{escape(report["pack_sha256"])}</code></footer></main>
    <script>{_JS}</script></body></html>"""


_CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f1f5f9;color:#142c45;font:15px/1.65 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
.wrap{max-width:1260px;padding:0 26px;margin:auto}
header{padding:34px 0 62px;background:#102842;color:white}
header b{font-size:13px;letter-spacing:2px;color:#70dfdc}
h1,h2,h3,p,figure{margin:0}
h1{font-size:clamp(26px,4vw,36px);line-height:1.3;margin:9px 0}
h2{font-size:20px;letter-spacing:.3px}
h3{font-size:16px;margin:22px 0 10px}
p{color:#466078;line-height:1.8;font-size:14px;margin:9px 0}
header p{color:#d1e0ef;margin:0}
.summary,.plots{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.summary{margin-top:-36px}
article{min-width:0;padding:22px 26px;background:white;border:1px solid #dce4ef;border-radius:15px;margin-bottom:18px}
.line{display:grid;grid-template-columns:1fr 1fr 2fr;align-items:center;margin-top:10px}
.line span:last-child{text-align:right}
.sub,small,footer,code{color:#516981;font-size:13px;font-weight:400}
.score,.warn{font-size:13px;padding:3px 10px;width:fit-content;border-radius:5px;font-weight:600}
.ok{background:#def7f1;color:#056655}.bad{background:#feeaec;color:#aa2131}
.warn{background:#fff1d0;color:#8c4b00}
.scroll{overflow:auto;margin:14px 0 8px}
table{border-spacing:0;width:100%;font-size:13px;text-align:center;white-space:nowrap}
td,th{padding:9px;border-bottom:1px solid #e2e9ef}
th{text-align:left;font-weight:600}
thead th{background:#eef4f8;color:#3d5772}
thead th:not(:first-child){text-align:center}
th[colspan]{color:#183752;font-size:15px}
.split{border-left:1px solid #dae3ec}
tbody tr:target{background:#fff2cc;scroll-margin-top:12vh}
tbody tr:hover{background:#edf8fc}
summary{color:#126897;font-weight:600;font-size:14px;cursor:pointer;padding:5px 0}
details a{color:#126897;text-decoration:none}details a:hover{text-decoration:underline}
.controls,.legend,nav,figcaption{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
.controls h2{margin-right:auto}
nav{gap:2px;background:#edf3f9;border-radius:9px;padding:3px}
button{font:inherit;font-size:14px;color:#38526a;background:none;border:0;padding:5px 15px;border-radius:7px;cursor:pointer}
button[aria-pressed=true]{background:#123754;color:#fff}
.legend{margin-top:18px;gap:8px 21px;font-size:14px}
.head{--ink:#086bd5}.head_right{--ink:#7946bf}.left{--ink:#00806d}.right{--ink:#db7a03}
i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:7px;background:var(--ink)}
i.limit{border:1.5px dashed #65849f}i.alert{border:2px solid #d12b4c}
figure{padding:12px 18px 0;background:#f8fbfd;border:1px solid #dce7ef;border-radius:12px}
figcaption{font-weight:650;justify-content:space-between}
svg{display:block;width:100%;max-height:440px;margin:auto;text-anchor:middle;font-size:13px;fill:#486379}
.axis,.grid{stroke:#97b0c6;stroke-width:1;fill:none}.grid{stroke:#dce7ef}
svg .limit{stroke:#65849f;stroke-width:1.5;stroke-dasharray:5 5;fill:none}
svg .alert{stroke:#d12b4c;stroke-width:1.8;fill:none}
.dot{fill:var(--ink);stroke:white;stroke-width:1.5}
.point:hover .dot,.point:focus .dot{stroke:#122d46;stroke-width:3}
.frames td{line-height:1.85;color:#496278}
[data-status=pass] b{color:#056655}
[data-status=fail] b{color:#b11633}
footer{overflow-wrap:anywhere;margin:20px 0 35px}
@media(max-width:900px){.summary,.plots{grid-template-columns:1fr}.summary{gap:0}}
@media(max-width:600px){.wrap{padding:0 10px}article{padding:16px 13px}.line{font-size:13px;grid-template-columns:1fr 1fr auto}
.sub{font-size:12px}button{padding:4px 8px}figure{padding:10px 0}figcaption{padding:0 12px}}
@media print{nav{display:none}section[hidden]{display:block}.scroll{overflow:visible}
table,.score,code{font-size:8pt}td,th{padding:4px}.plots{grid-template-columns:1fr 1fr}
.plots,tr,h3{break-inside:avoid}article{padding:8px}header{color:#122d46;background:white}header p,header b{color:#38526a}}
"""

_JS = """
const all = sel => document.querySelectorAll(sel)
function activate(selector, handler, initial) {
  const list = all(selector)
  function select(button) {
    list.forEach(b => b.setAttribute('aria-pressed', b === button))
    handler(button)
  }
  list.forEach(b => b.onclick = () => select(b))
  select(initial || list[0])
}
function siteAtHash(hash=location.hash) {
  const row = document.getElementById(hash.slice(1))
  return Array.from(all('[data-choice]')).find(b => b.dataset.choice === row?.closest('section')?.dataset.site)
}
activate('[data-choice]', b => {
  all('section').forEach(s => s.hidden = s.dataset.site !== b.dataset.choice)
}, siteAtHash())
window.addEventListener('hashchange', () => siteAtHash()?.click())
all('details a').forEach(a => a.onclick = () => siteAtHash(a.hash)?.click())
activate('[data-plane]', b => {
  const [x,y] = b.dataset.plane
  all('.horizontal').forEach(el => el.textContent = 'Δ' + x)
  all('.vertical').forEach(el => el.textContent = 'Δ' + y)
  all('.point').forEach(el => {
    const v = el.dataset.xyz.split(' ')
    el.setAttribute('transform', 'translate(' + v['XYZ'.indexOf(x)] + ' ' + -v['XYZ'.indexOf(y)] + ')')
  })
})
"""
