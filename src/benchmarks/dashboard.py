"""Build a standalone, offline dashboard from audited runs.csv."""

import csv
import json
import math

from weaveinfer.benchmarks.config import ENGINE_NAMES

METRICS = {
    "output_tok_s": [
        "实际输出吞吐",
        "token/s",
        "↑ 越高越好",
        "实际生成的 token 总数除以整轮耗时，包含队列排空时间。",
    ],
    "goodput_rps": [
        "SLO Goodput",
        "请求/s",
        "↑ 越高越好",
        "达标请求数除以整轮耗时。达标要求首个非空文本事件延迟 ≤ 2 秒且最大 SSE 间隔 ≤ 200 毫秒。",
    ],
    "ttft_p95_ms": [
        "TTFT P95（含客户端排队）",
        "ms",
        "↓ 越低越好",
        "从计划发送请求到收到首个非空文本事件的延迟，包含等待客户端并发名额的时间。",
    ],
    "dispatch_ttft_p95_ms": [
        "TTFT P95（扣除客户端排队）",
        "ms",
        "↓ 越低越好",
        "先从每个请求的 TTFT 中扣除客户端排队时间，再计算 P95。",
    ],
    "mean_output_tokens": [
        "平均实际输出长度",
        "token/请求",
        "参考值",
        "每条已完成请求实际生成的 token 数。提前遇到 EOS 会缩短输出。",
    ],
    "slo_pct": [
        "SLO 达标率",
        "%",
        "↑ 越高越好",
        "首个非空文本事件延迟 ≤ 2 秒且最大 SSE 间隔 ≤ 200 毫秒的成功请求占全部请求的比例。",
    ],
    "sse_gap_p95_ms": [
        "SSE 间隔 P95",
        "ms",
        "↓ 越低越好",
        "汇总所有相邻非空文本事件的时间差。一个 SSE 事件可能包含多个 token。",
    ],
    "latency_p95_ms": ["端到端延迟 P95", "ms", "↓ 越低越好", "从计划发送请求到请求完成的延迟，含客户端排队。"],
}
STATUS = {
    "missing": "暂无数据",
    "failed": "运行失败",
    "unsupported": "不支持",
    "not_run_after_error": "中断后未运行",
    "partial": "部分失败",
    "incomplete": "未完成",
}


def read_data(path, plan):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            tag, engine, model, version = (r[k] for k in ("tag", "engine", "model", "version"))
            shape = int(r["input_length"]), int(r["output_length"])
            c = int(r["concurrency"])
            if engine not in plan.engines or list(shape) not in plan.shapes or c not in plan.concurrency:
                raise ValueError(f"Unexpected case: {tag} {engine} {shape} C{c}")
            if plan.models.get(tag) != model or plan.engines[engine] != version:
                raise ValueError("Model or version differs from frozen benchmark plan")
            key = f"{tag}/{shape[0]}/{shape[1]}/{c}/{engine}"
            if key in rows:
                raise ValueError(f"Duplicate case: {key}")
            if r["status"] != "completed":
                rows[key] = STATUS.get(r["status"], "不可用")
                continue
            if (r["audited"], r["completed"], r["requests"], r["failures"]) != (
                "True",
                str(plan.requests),
                str(plan.requests),
                "0",
            ):
                raise ValueError(f"Invalid completed case: {key}")
            values = {k: float(r[k]) for k in METRICS if r.get(k)}
            if any(v < 0 or not math.isfinite(v) for v in values.values()):
                raise ValueError(f"Invalid measurement: {key}")
            rows[key] = values
    if len(rows) != plan.size:
        raise ValueError("runs.csv does not cover the frozen matrix")
    engines = {key: f"{ENGINE_NAMES[key]} {version}" for key, version in plan.engines.items()}
    return {
        "models": plan.models,
        "engines": engines,
        "names": ENGINE_NAMES,
        "rows": rows,
        "shapes": plan.shapes,
        "concurrency": plan.concurrency,
        "metrics": METRICS,
    }


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>单卡推理对比 · WeaveInfer</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f6f9;color:#14233d;font:14px/1.5 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1450px;margin:auto;padding:clamp(14px,2.4vw,36px)}
header,.controls,.meta,#legend,footer{display:flex;align-items:center;gap:10px 20px;flex-wrap:wrap}
header,.meta,footer{justify-content:space-between}
h1{font-size:clamp(22px,2.4vw,31px);letter-spacing:-.02em;margin:0}
p,footer,.meta{font-size:13px;color:#465773;margin:6px 0}
#progress{border:1px solid #c8d4e6;border-radius:24px;padding:5px 13px;font-weight:600}
.controls{margin-top:18px;gap:12px}
label{display:flex;align-items:center;gap:9px;font-weight:600}
select{max-width:100%;min-width:0;background:white;color:inherit;font:inherit;padding:8px;border:1px solid #becbdc;border-radius:7px}
select:focus-visible{outline:3px solid #2475cf;outline-offset:2px}
#unit{color:#244879;font-weight:650}
.meta{margin:15px 0 9px}
.weaveinfer{--color:#08786e}.vllm{--color:#375acb}.sglang{--color:#bb5a16}
#legend span:before{content:"";display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:6px;background:var(--color)}
#charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,335px),1fr));gap:14px}
section{background:white;border:1px solid #d9e1ec;border-radius:12px;padding:0 14px 7px}
table{width:100%;border-collapse:collapse;table-layout:fixed}
caption{text-align:left;padding:13px 0;font-size:16px;font-weight:700}
caption small{float:right;color:#526481;font-size:13px;font-weight:500;line-height:24px}
tbody{border-top:1px solid #e1e7ef}
td,th{text-align:left;line-height:24px;padding:0;font-size:13px}
tr:first-child>*{padding-top:8px}tr:last-child>*{padding-bottom:8px}
th[scope=rowgroup]{color:#586783;padding-bottom:8px}
th[scope=row]{font-weight:500}
td:last-child{text-align:right;font-weight:650;white-space:nowrap}
.track,.track i{height:9px;border-radius:2px;background:#edf1f7}
.track i{display:block;background:var(--color)}
td.gap{color:#69778e;font-size:12px;font-weight:400}
footer{margin-top:13px}
@media(max-width:920px){#charts{grid-template-columns:1fr}label{width:100%;white-space:nowrap}select{flex:1}}
@media(max-width:390px){main{padding:7px}section{padding:0 8px}td,th{font-size:12px}}
@media print{body{background:white}main{padding:0}#charts{grid-template-columns:repeat(3,1fr);gap:6px}section{break-inside:avoid;padding:0 6px}*{print-color-adjust:exact}}
</style>
<main>
<header><h1>单卡推理对比</h1><span id="progress"></span></header>
<p>__DESCRIPTION__</p>
<div class="controls">
<label>模型<select id="model"></select></label>
<label>指标<select id="metric"></select></label>
<span id="unit"></span>
</div>
<p id="description"></p>
<div class="meta"><div id="legend"></div><span id="coverage" aria-live="polite"></span></div>
<div id="charts"></div>
<footer>
<span>C 表示客户端并发。输出长度为上限，遇到 EOS 可提前结束。</span>
<span>各图共用零起点与同一量程。不支持的配置不计为零。</span>
</footer>
<noscript>请启用 JavaScript 以便在本地查看图表。</noscript>
</main>
<script>
const data = __DATA__;
const el = id => document.getElementById(id);
const model = el('model'), metric = el('metric');
const engines = Object.keys(data.engines);
const count = rows => rows.filter(v => typeof v === 'object').length;
const perModel = data.shapes.length * data.concurrency.length * engines.length;
for (const [tag,name] of Object.entries(data.models)) model.add(new Option(name.split('/').pop(), tag));
for (const [key,[label]] of Object.entries(data.metrics)) metric.add(new Option(label,key));
for (const engine of engines) {
  const chip = document.createElement('span');
  chip.className = engine;
  chip.textContent = data.engines[engine];
  el('legend').append(chip);
}
el('progress').textContent = '已完成 ' + count(Object.values(data.rows)) + ' / ' + perModel * model.length + ' 组';
const unsupported = Object.values(data.rows).filter(r => r === '不支持').length;
if (unsupported) el('progress').textContent += '，另有 ' + unsupported + ' 组不支持';
const format = new Intl.NumberFormat('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2});
function render() {
  const key = metric.value;
  const [,unit,goal,description] = data.metrics[key];
  const lookup = (length,limit,c,e) => data.rows[[model.value,length,limit,c,e].join('/')] ?? '暂无数据';
  const rows = data.shapes.flatMap(([length,limit]) => data.concurrency.flatMap(c => engines.map(e => lookup(length,limit,c,e))));
  const values = rows.map(row => row[key]).filter(Number.isFinite);
  const max = key === 'slo_pct' ? 100 : Math.max(0,...values);
  el('unit').textContent = unit + ' · ' + goal;
  el('description').textContent = description;
  el('coverage').textContent = '当前模型已完成 ' + count(rows) + ' / ' + perModel + ' 组';
  if (rows.includes('不支持')) {
    el('coverage').textContent += ' · 部分配置缺少兼容后端';
  }
  function line(length,limit,c,e,i) {
    const row = lookup(length,limit,c,e), n = row[key];
    const title = i === 0 ? '<th scope="rowgroup" rowspan="' + engines.length + '">C' + c + '</th>' : '';
    const head = '<tr class="' + e + '">' + title + '<th scope="row">' + data.names[e] + '</th>';
    if (!Number.isFinite(n)) {
      return head + '<td class="gap" colspan="2">— ' + (typeof row === 'string' ? row : '无此指标') + '</td></tr>';
    }
    const width = max ? (100*n/max) : 0;
    return head + '<td><div class="track"><i style="width:' + width + '%"></i></div></td><td>' + format.format(n) + '</td></tr>';
  }
  el('charts').innerHTML = data.shapes.map(([length,limit]) =>
    '<section><table><caption>输入 ' + length + '<small>输出上限 ' + limit + '</small></caption>' +
    '<colgroup><col style="width:38px"><col style="width:79px"><col><col style="width:88px"></colgroup>' +
    data.concurrency.map(c => '<tbody>' + engines.map((e,i) => line(length,limit,c,e,i)).join('') + '</tbody>').join('') +
    '</table></section>'
  ).join('');
}
model.onchange = metric.onchange = render;
render();
</script>
</html>
"""


def render(directory, plan):
    payload = json.dumps(read_data(directory / "runs.csv", plan), ensure_ascii=False, separators=(",", ":"))
    description = (
        f"BF16 · 单轮 · 每组 {plan.requests} 条请求，另预热 {plan.warmup} 条 · "
        f"{plan.prefix_share}% 共享前缀 · {plan.arrival.title()} {plan.rate} 请求/秒 · "
        f"服务端并发上限 {max(plan.concurrency)}"
    )
    page = PAGE.replace("__DESCRIPTION__", description).replace("__DATA__", payload.replace("<", r"\u003c"))
    page = page.replace("≤ 200 毫秒", f"≤ {plan.itl_slo_ms} 毫秒").replace("≤ 2 秒", f"≤ {plan.ttft_slo_ms} 毫秒")
    (directory / "dashboard.html").write_text(page, encoding="utf8")
