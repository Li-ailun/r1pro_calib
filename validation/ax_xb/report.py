"""Render the AX=XB pair audit as one local HTML file."""
import json
from pathlib import Path
here = Path(__file__).resolve().parent
d = json.loads((here/'matrices.json').read_text())
def slim(value):
    if isinstance(value, list): return [slim(v) for v in value]
    if isinstance(value, dict): return {k:slim(v) for k,v in value.items()}
    return round(value,9) if isinstance(value,float) else value
data = dict(X=d['X'],summary=d['summary'],pairs=[
    {key:value for key,value in p.items() if key not in ('B_pnp_inv_B_pred','png_mm','png_deg')}
    for p in d['pairs']])
payload=json.dumps(slim(data),separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c')
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>手眼标定 · B 矩阵复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f6fa;color:#132e48;font:15px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header{background:#102942;color:white;padding:32px 0 56px}header b{color:#74e1d3;letter-spacing:.12em}
.wrap{width:min(1200px,96%);margin:auto}main.wrap{margin-top:-29px}h1{font-size:32px;margin:8px 0}h2{font-size:20px;margin:0}p{margin:.6em 0;color:#49617b}header p{color:#d9e4f0}
section{background:white;padding:22px 24px;border-radius:16px;border:1px solid #dbe4ef;margin-bottom:18px}
.flex,.tabs,.inputs{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.flex{justify-content:space-between}
button,select{font:inherit;border:1px solid #d2dfeb;background:#f7fafc;color:#244665;border-radius:7px;padding:6px 13px;cursor:pointer;max-width:100%}
button:hover,select:focus{background:#e4f4f4}button.on{color:white;background:#12646d;border-color:#12646d}
table{border-collapse:collapse;white-space:nowrap;width:100%;text-align:right;font-size:14px}
th,td{padding:10px;border-bottom:1px solid #dee6ef}th{text-align:right;background:#eff5fa;color:#405b77}td:first-child,th:first-child{text-align:left}
tr[data-key]{cursor:pointer}tbody tr:hover,tr.chosen{background:#e6f6f5}tr.chosen td:first-child{box-shadow:inset 4px 0 #06837c}
.ok,.bad{border-radius:6px;padding:3px 10px;font-weight:650;display:inline-block}.ok{color:#136456;background:#d7f5ec}.bad{color:#a12334;background:#fee6e4}
.scroll{overflow:auto}.matrices{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:10px 0}
figure{margin:0;border-radius:12px;padding:14px;background:#f6f9fc;min-width:0;border:1px solid #dfe8f2}
figcaption{font-weight:650}pre{font:clamp(12px,1.24vw,16px)/1.85 monospace;margin:8px 0 0;overflow:auto}
em{color:#086d77;font-style:normal;font-weight:bold}.inputs{margin:16px 0}.numbers{margin:16px 0;display:flex;gap:14px;flex-wrap:wrap}
.numbers div{padding:12px 16px;background:#f2f6fa;border-radius:10px;flex:auto}.numbers b{font-size:18px;display:block}details summary{cursor:pointer;color:#087171}
a{color:#066e85}footer{padding:0 6px 24px;line-height:2}code{overflow-wrap:anywhere}
@media(max-width:800px){.matrices{grid-template-columns:1fr}section{padding:15px}pre{font-size:clamp(11px,2.8vw,15px)}h1{font-size:25px}}
</style>
<header><div class="wrap"><b>R1 PRO　 /　 AX = XB</b><h1>相机运动预测与棋盘观测的差距</h1>
<p>165 张原图　·　冻结安装外参 X　·　只比较同一相机、同一轮、同一固定板位的两帧</p></div></header>
<main class="wrap">
<section><div class="flex"><h2>相对运动误差</h2><div class="tabs" id="tabs"></div></div>
<p id="context"></p>
<div class="scroll"><table><thead><tr><th>相机与版本</th><th>帧对数</th><th>中位数</th><th>P95</th><th>最大值</th><th>参考范围内</th></tr></thead><tbody id="stats"></tbody></table></div>
<p>表内为平移 mm / 旋转 °，两项分别统计，极值可能来自不同帧对。沿用 5 mm 和 0.5° 仅作参考。不同帧对共享图像，不能当作独立试验。点击任意行核对矩阵。</p></section>
<section><div class="flex"><h2 id="subtitle"></h2><span id="pass"></span></div>
<div class="inputs"><select id="sort" aria-label="排序"><option value="time">采集顺序</option><option value="mm">平移差从大到小</option><option value="deg">角度差从大到小</option></select>
<select id="index" aria-label="帧对"></select><button id="prev">上一对</button><button id="next">下一对</button></div>
<code id="ids"></code><div id="numbers" class="numbers"></div>
<div class="matrices" id="b"></div>
<p>矩阵最后一列的前三项是平移，单位为米。ΔXYZ 是预测平移减观测平移，在第 j 帧的光学坐标系中表示。旋转差取两个旋转之间的最短转角。</p>
<details open><summary>核对输入 A 和 X</summary><div class="matrices" id="ax"></div></details>
</section>
<section><h2>如何解读</h2>
<p>i 先拍，j 后拍。G 是基座下的安装连杆位姿，头部取 torso_link4，腕部取同侧 gripper_link。X 将相机光学系变到安装连杆系。rigid 用原始反馈，joint 先用配套偏置与重力矩模型修正手臂角再计算 G。头部共用一套参数。</p>
<p>C 由每张图保存的 88 个角点、物理原点和内参独立解算，将棋盘系变到光学系。已从 PNG 重检角点复核。B<sub>观测</sub> 是视觉估计，受角点、相机模型和固定板稳定性影响。</p>
<p>若全部 G 同时左乘一个固定变换 H，(HGⱼ)⁻¹(HGᵢ) = Gⱼ⁻¹Gᵢ。相对运动对这种共同偏差不敏感。判断头腕在同一基座下能否给出一致的位置，请另看<a href="../common_01/comparison.html">四路共板报告</a>。</p></section>
<footer><a href="pairs.csv">逐对误差 CSV</a>　·　<a href="matrices.json">全部矩阵 JSON</a>　·　复算命令 <code>python3 -B validation/ax_xb/check.py &amp;&amp; python3 -B validation/ax_xb/report.py</code></footer>
</main><script>
const d=__DATA__;
const $=id=>document.getElementById(id)
const names={head:'头部左目',left:'左腕',right:'右腕'}
const title=k=>names[k.split('/')[1]]+'  '+({'shared':'共用','joint':'joint','rigid':'rigid'})[k.split('/')[2]]
const sets={valid:['手眼验证','头部 5 张，双腕各两轮、每轮 5 张。仅在各轮内部两两配对。'],common:['新共板验证','每腕 3 个板位，每个板位 5 张，分别组成 10 对。头部在各板位内保持静止，不用于检验头部运动。'],train:['手眼训练','头部 30 张，双腕各两轮、每轮 20 张。这些图像参与过参数拟合。'],mixed:['训练与验证配对','同一轮中选一张训练图和一张验证图。包含参与拟合的图像，请与留出验证分开解读。']}
const batches={round_1:'第 1 轮',round_2:'第 2 轮',left:'左侧板位',center:'中央板位',right:'右侧板位'}
const fmt=v=>v.mm.toFixed(3)+' / '+v.deg.toFixed(4)+'°'
let rows=[],key=''
function setGroup(group){
 $('tabs').innerHTML=Object.keys(sets).map(k=>'<button class="'+(group===k?'on':'')+'" onclick="setGroup(&quot;'+k+'&quot;)">'+sets[k][0]+'</button>').join('')
 $('context').textContent=sets[group][1]
 const keys=Object.keys(d.summary).filter(k=>k.split('/')[0]===group)
 $('stats').innerHTML=keys.map(k=>{let v=d.summary[k];return '<tr data-key="'+k+'"><td><strong>'+title(k)+'</strong></td><td>'+v.pairs+'</td><td>'+fmt(v.median)+'</td><td>'+fmt(v.p95)+'</td><td>'+fmt(v.max)+'</td><td><span class="'+(v.pairs===v.within_reference?'ok':'bad')+'">'+v.within_reference+' / '+v.pairs+'</span></td></tr>'}).join('')
 document.querySelectorAll('tr[data-key]').forEach(tr=>tr.onclick=()=>choose(tr.dataset.key))
 choose(keys.find(k=>k.endsWith('left/joint'))||keys[0])
}
function choose(k){
 key=k
 document.querySelectorAll('tr[data-key]').forEach(tr=>tr.classList.toggle('chosen',k===tr.dataset.key))
 $('subtitle').textContent=title(k)+'　·　逐对核对'
 rows=d.pairs.filter(p=>[p.group,p.camera,p.version].join('/')===key)
 const f=$('sort').value
 if(f!=='time') rows.sort((a,b)=>b[f]-a[f])
 $('index').innerHTML=rows.map((p,i)=>'<option value="'+i+'">'+(i+1)+' / '+rows.length+'　'+batches[p.batch]+'　'+p.mm.toFixed(3)+' mm　'+p.deg.toFixed(4)+'°</option>').join('')
 show(0)
}
function matrix(label,M){
 const body=M.map(row=>row.map((v,i)=>{const str=(Math.abs(v)<5e-8?0:v).toFixed(7).padStart(10);return i===3?'<em>'+str+'</em>':str}).join('  ')).join('\\n')
 return '<figure><figcaption>'+label+'</figcaption><pre>'+body+'</pre></figure>'
}
function show(i){
 const p=rows[i]
 $('index').selectedIndex=i
 $('ids').textContent=p.i.split('/').at(-1)+'　→　'+p.j.split('/').at(-1)
 const ok=p.mm<=5&&p.deg<=.5
 $('pass').className=ok?'ok':'bad'
 $('pass').textContent=ok?'参考范围内':'超出参考范围'
 $('numbers').innerHTML='平移差<b>'+p.mm.toFixed(3)+' mm</b>|旋转差<b>'+p.deg.toFixed(4)+'°</b>|ΔXYZ（mm）<b>'+p.delta_xyz_mm.map(v=>(v>0?'+':'')+v.toFixed(3)).join('　')+'</b>'
 $('numbers').innerHTML=$('numbers').innerHTML.split('|').map(s=>'<div>'+s+'</div>').join('')
 $('b').innerHTML=matrix('B 预测　X⁻¹ A X',p.B_pred)+matrix('B 观测　Cⱼ Cᵢ⁻¹',p.B_pnp)
 $('ax').innerHTML=matrix('A　Gⱼ⁻¹ Gᵢ',p.A)+matrix('X　相机安装外参',d.X[p.X_key])
}
$('prev').onclick=()=>show(($('index').selectedIndex+rows.length-1)%rows.length)
$('next').onclick=()=>show(($('index').selectedIndex+1)%rows.length)
$('index').onchange=()=>show($('index').selectedIndex)
$('sort').onchange=()=>choose(key)
setGroup('valid')
</script></html>"""
(here/'index.html').write_text(page.replace('__DATA__',payload),encoding='utf8')
