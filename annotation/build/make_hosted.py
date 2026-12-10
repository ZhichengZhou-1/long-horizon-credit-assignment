"""Build the hosted (claude.ai Artifact) version of the blind package: the same 50 trajectories,
instructions and label template as blind/, as one page that shows a trajectory per #T01..#T50.

Every trajectory's HTML is made by make_package.trajectory_body() and must appear verbatim in the
matching blind/trajectories/Txx.html, so both versions show exactly the same content. The page lets
viewers save labels_template.csv through the `downloads` capability (plain download links do not
work in the Artifact viewer) and also shows the template text with a copy button.

Usage: python3 make_hosted.py OUT_DIR    (writes OUT_DIR/index.html and OUT_DIR/trajectories.json;
       run make_package.py first, then publish index.html with trajectories.json beside it)
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_package as mp  # noqa: E402

# hosted-only wording: no index.html / file copy on a web page
SUBST = {
    'zh': [('英文版 `INSTRUCTIONS_en.md` 内容相同。', '英文版在下面，内容相同。'),
           ('复制一份 `labels_template.csv`，改名为 `labels_<你的名字缩写>.csv`，每条轨迹填一行：',
            '用页面上方的按钮下载表格模板 `labels_template.csv`（下载不了就用“复制表格内容”），'
            '改名为 `labels_<你的名字缩写>.csv`，每条轨迹填一行：'),
           ('用浏览器打开 `index.html`，点编号进入每条轨迹。',
            '在下面的轨迹列表里点编号进入每条轨迹。网址末尾会变成 `#T01` 这样的编号，可以收藏，下次接着标。')],
    'en': [('The Chinese version `INSTRUCTIONS_zh.md` says the same.', 'The Chinese version above says the same.'),
           ('Copy `labels_template.csv`, rename it to `labels_<your initials>.csv`, and fill in one row per trajectory:',
            'Download the template `labels_template.csv` with the button near the top of this page (or use '
            '“Copy the template text”), rename it to `labels_<your initials>.csv`, and fill in one row per trajectory:'),
           ('Open `index.html` in a web browser and click an ID.',
            'Click an ID in the list below. The address then ends in the ID (e.g. `#T01`), so you can bookmark '
            'your place.')],
}

CSS = """
/* Layout: one reading column; the start view (label sheet, instructions, list of 50) and one view per
   trajectory (#T01-#T50) share it. Chips = clickable page elements, ink = what the agent did. */
:root {
  --bg: #f6f7f9; --fg: #1a1d21; --muted: #5d6470; --card: #ffffff; --line: #d7dbe1; --well: #eef1f4;
  --chip: #e4ebf6; --chip-line: #9db2d4; --ink: #0b55ad; --on-ink: #ffffff; --warn: #9a4600;
  --goal: #ecf2fb; --goal-line: #8ba8d4;
  --font-body: "IBM Plex Sans", system-ui, -apple-system, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei",
               "Noto Sans SC", sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #14161a; --fg: #e3e6ea; --muted: #9aa2ad; --card: #1c1f24; --line: #333942; --well: #181b20;
    --chip: #1e2a3b; --chip-line: #47628b; --ink: #8dbbff; --on-ink: #10151c; --warn: #ffad66;
    --goal: #18212d; --goal-line: #3f5c86; color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #14161a; --fg: #e3e6ea; --muted: #9aa2ad; --card: #1c1f24; --line: #333942; --well: #181b20;
  --chip: #1e2a3b; --chip-line: #47628b; --ink: #8dbbff; --on-ink: #10151c; --warn: #ffad66;
  --goal: #18212d; --goal-line: #3f5c86; color-scheme: dark;
}
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--fg); font: 15px/1.55 var(--font-body); }
main { max-width: 880px; margin: 0 auto; padding-block: 20px 56px;
       padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
h1 { font-size: 1.6rem; line-height: 1.25; margin: 6px 0 10px; text-wrap: balance; }
h2 { font-size: 1.1rem; line-height: 1.3; margin: 0 0 8px; text-wrap: balance; }
h3 { font-size: 1rem; margin: 18px 0 6px; }
a { color: var(--ink); }
a:focus-visible, button:focus-visible, summary:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }
code { font-family: var(--font-mono); font-size: 0.86em; }
.lead { color: var(--muted); max-width: 65ch; margin: 0 0 12px; }
.sheet { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 16px; margin: 12px 0; }
.sheet .row { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; }
.sheet p { margin: 0 0 8px; max-width: 65ch; }
button { font: inherit; color: var(--fg); background: var(--card); border: 1px solid var(--line); border-radius: 6px;
         padding: 6px 12px; cursor: pointer; }
button.primary { background: var(--ink); border-color: var(--ink); color: var(--on-ink); font-weight: 600; }
.status { color: var(--muted); font-size: 0.9rem; }
.sheet details { margin-top: 8px; }
.sheet summary { cursor: pointer; }
pre.csv { font: 13px/1.4 var(--font-mono); background: var(--well); border: 1px solid var(--line); border-radius: 6px;
          padding: 8px 10px; max-height: 12rem; overflow: auto; margin: 8px 0; }
details.instr { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 0 16px; margin: 12px 0; }
details.instr > summary { cursor: pointer; font-weight: 600; padding: 10px 0; }
.instr p, .instr li { max-width: 65ch; }
.instr blockquote { margin: 8px 0; padding: 6px 12px; border: 1px solid var(--goal-line); background: var(--goal);
                    border-radius: 6px; }
#list { margin-top: 24px; scroll-margin-top: 12px; }
.grid { list-style: none; padding: 0; margin: 8px 0 0; display: grid; gap: 8px;
        grid-template-columns: repeat(auto-fill, minmax(7.5rem, 1fr)); }
.grid a { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; padding: 8px 10px;
          border: 1px solid var(--line); background: var(--card); border-radius: 6px; text-decoration: none; color: var(--fg); }
.grid a:hover { border-color: var(--ink); }
.grid b { font-family: var(--font-mono); color: var(--ink); }
.grid span { color: var(--muted); font-size: 0.85rem; font-variant-numeric: tabular-nums; }
.nav { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 0.92rem; margin: 6px 0; }
.loading { color: var(--muted); padding: 24px 0; }
/* one trajectory (HTML from make_package.trajectory_body) */
.goal { background: var(--goal); border: 1px solid var(--goal-line); border-radius: 8px; padding: 10px 12px; margin: 10px 0; }
.step { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; margin: 16px 0; }
.lbl { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 10px 0 4px; }
.page { background: var(--well); border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; font-size: 0.93rem; }
.page div { padding: 1px 0; overflow-wrap: anywhere; }
.page .hdr { color: var(--muted); font-style: italic; }
.page .prod { display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 10px; padding: 4px 0;
              border-bottom: 1px dashed var(--line); }
.page .prod > span:nth-child(2) { flex: 1 1 14rem; min-width: 0; }
.page .prod .price { color: var(--muted); white-space: nowrap; font-variant-numeric: tabular-nums; }
.b { display: inline-block; background: var(--chip); border: 1px solid var(--chip-line); border-radius: 4px;
     padding: 0 6px; margin: 1px 0; font-size: 0.86rem; }
.cut { color: var(--muted); font-style: italic; }
.think { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 0.93rem; }
.action { margin-top: 8px; }
.action code { color: var(--ink); font-weight: 600; font-size: 0.95rem; overflow-wrap: anywhere; }
.note { color: var(--warn); font-size: 0.9rem; margin-top: 4px; }
.end { border-top: 2px solid var(--line); margin-top: 20px; padding-top: 10px; }
"""

SCRIPT = """
(function () {
  var IDS = %(ids)s;
  var CSV = %(csv)s;
  var start = document.getElementById('start'), view = document.getElementById('view');
  var box = document.getElementById('traj');
  var loading = null;

  function load() {
    if (!loading) {
      loading = fetch('trajectories.json').then(function (r) {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.json();
      }).then(function (rows) {
        var m = {};
        rows.forEach(function (t) { m[t.id] = t; });
        return m;
      });
      loading.catch(function () { loading = null; });
    }
    return loading;
  }

  function link(href, text) {
    var a = document.createElement('a');
    a.href = href;
    a.textContent = text;
    return a;
  }

  function setNav(id) {
    var i = IDS.indexOf(id);
    document.querySelectorAll('#view .nav').forEach(function (nav) {
      nav.textContent = '';
      nav.appendChild(link('#list', '\\u2190 全部轨迹 / All trajectories'));
      if (i > 0) nav.appendChild(link('#' + IDS[i - 1], '\\u2190 ' + IDS[i - 1]));
      if (i < IDS.length - 1) nav.appendChild(link('#' + IDS[i + 1], IDS[i + 1] + ' \\u2192'));
    });
  }

  function route() {
    var id = location.hash.slice(1);
    if (IDS.indexOf(id) < 0) {
      view.hidden = true;
      start.hidden = false;
      if (id === 'list') document.getElementById('list').scrollIntoView();
      return;
    }
    start.hidden = true;
    view.hidden = false;
    setNav(id);
    box.innerHTML = '';
    var wait = document.createElement('p');
    wait.className = 'loading';
    wait.textContent = '正在加载 ' + id + ' \\u2026 / Loading ' + id + ' \\u2026';
    box.appendChild(wait);
    window.scrollTo(0, 0);
    load().then(function (m) {
      if (location.hash.slice(1) !== id) return;
      box.innerHTML = m[id].html;  // built and escaped by make_hosted.py, same as the zip pages
    }, function () {
      wait.textContent = '轨迹没有加载成功，请刷新页面。 / The trajectories did not load; reload the page.';
    });
  }
  window.addEventListener('hashchange', route);
  route();

  var dlBtn = document.getElementById('save-csv'), dlStatus = document.getElementById('save-status');
  var downloads = null;
  if (window.claude && typeof window.claude.use === 'function') {
    window.claude.use('downloads').then(function (d) {
      downloads = d;
      if (d) dlBtn.hidden = false;
    }, function () {});
  }
  dlBtn.addEventListener('click', function () {
    if (!downloads) return;
    dlStatus.textContent = '';
    downloads.save({ filename: 'labels_template.csv', data: '\\ufeff' + CSV }).then(function () {
      dlStatus.textContent = '已保存 / Saved';
    }, function (e) {
      var code = e && e.code;
      if (code === 'declined') return;
      if (code === 'rate_limited') { dlStatus.textContent = '请稍后再试 / Try again in a moment'; return; }
      dlBtn.hidden = true;
      dlStatus.textContent = '这里没法保存文件，请用“复制表格内容”。 / Saving is not available here; use “Copy the template text”.';
    });
  });

  var pre = document.getElementById('csv-text'), copyStatus = document.getElementById('copy-status');
  document.getElementById('copy-csv').addEventListener('click', function () {
    function selectIt() {
      var r = document.createRange();
      r.selectNodeContents(pre);
      var s = window.getSelection();
      s.removeAllRanges();
      s.addRange(r);
      copyStatus.textContent = '已选中，按 Cmd/Ctrl+C 复制 / Selected: press Cmd/Ctrl+C';
    }
    try {
      navigator.clipboard.writeText(CSV).then(function () {
        copyStatus.textContent = '已复制 / Copied';
      }, selectIt);
    } catch (err) { selectIt(); }
  });
})();
"""


def instructions(lang):
    text = open(os.path.join(mp.BLIND, 'INSTRUCTIONS_%s.md' % lang), encoding='utf-8').read()
    for old, new in SUBST[lang]:
        assert text.count(old) == 1, (lang, old)
        text = text.replace(old, new)
    return mp.md_to_html(text.split('\n', 1)[1])


def main(out):
    key = list(csv.DictReader(open(os.path.join(mp.PRIVATE, 'key.csv'))))
    restored = {}
    for line in open(os.path.join(mp.PRIVATE, 'restored.jsonl')):
        r = json.loads(line)
        restored[(r['idx'], r['k'])] = r
    rows, ids = [], []
    for e in key:
        r = restored[(int(e['idx']), int(e['k']))]
        frag = mp.trajectory_body(e, r)
        zip_page = open(os.path.join(mp.BLIND, 'trajectories', e['anon_id'] + '.html'), encoding='utf-8').read()
        assert frag in zip_page, 'hosted content differs from the zip page ' + e['anon_id']
        rows.append({'id': e['anon_id'], 'steps': len(r['steps']), 'html': frag})
        ids.append(e['anon_id'])
    assert ids == ['T%02d' % i for i in range(1, len(ids) + 1)]
    blank = ',' * (len(mp.TEMPLATE_COLUMNS) - 1)
    template = ','.join(mp.TEMPLATE_COLUMNS) + '\r\n' + ''.join('%s%s\r\n' % (i, blank) for i in ids)
    zip_template = open(os.path.join(mp.BLIND, 'labels_template.csv'), encoding='utf-8-sig', newline='').read()
    assert template == zip_template, 'template differs from blind/labels_template.csv'
    steps_total = sum(x['steps'] for x in rows)

    grid = '\n'.join('<li><a href="#%s"><b>%s</b><span>%d 步 · %d steps</span></a></li>'
                     % (x['id'], x['id'], x['steps'], x['steps']) for x in rows)
    page = '\n'.join([
        '<title>WebShop Trajectory Annotation</title>',
        '<meta name="claude:viewport-fit-sides" content="cover">',
        '<link rel="preconnect" href="https://fonts.googleapis.com">',
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>',
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600'
        '&family=IBM+Plex+Sans:wght@400;600&display=swap">',
        '<style>%s</style>' % CSS,
        '<main>',
        '<section id="start">',
        '<h1>WebShop 轨迹标注 / WebShop trajectory annotation</h1>',
        '<p class="lead">%d 条轨迹，共 %d 步。请先读标注说明，再按编号标注。<br>%d trajectories, %d steps in total. '
        'Read the instructions first, then label the trajectories in ID order.</p>'
        % (len(rows), steps_total, len(rows), steps_total),
        '<div class="sheet"><h2>标注表 / Label sheet</h2>',
        '<p>每条轨迹在表里填一行，标完把文件发给组织者。<br>Fill in one row per trajectory and send the file to '
        'the organizer when you are done.</p>',
        '<div class="row"><button id="save-csv" class="primary" type="button" hidden>下载 labels_template.csv / '
        'Download</button><span id="save-status" class="status" role="status"></span></div>',
        '<details><summary>复制表格内容 / Copy the template text</summary>',
        '<p>复制后粘贴到文本编辑器，存成 UTF-8 编码的 .csv 文件。<br>Paste it into a text editor and save it as a '
        'UTF-8 .csv file.</p>',
        '<div class="row"><button id="copy-csv" type="button">复制 / Copy</button>'
        '<span id="copy-status" class="status" role="status"></span></div>',
        '<pre class="csv" id="csv-text">%s</pre></details></div>' % mp.esc(template.replace('\r\n', '\n')),
        '<details class="instr" open><summary>标注说明（中文）</summary>%s</details>' % instructions('zh'),
        '<details class="instr"><summary>Instructions (English)</summary>%s</details>' % instructions('en'),
        '<section id="list"><h2>轨迹 / Trajectories</h2><ul class="grid">%s</ul></section>' % grid,
        '</section>',
        '<section id="view" hidden><div class="nav"></div><div id="traj"></div><div class="nav"></div></section>',
        '</main>',
        '<script>%s</script>' % (SCRIPT % {'ids': json.dumps(ids),
                                           'csv': json.dumps(template.replace('\r\n', '\n'))
                                           .replace('<', '\\u003c')}),
    ])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'index.html'), 'w', encoding='utf-8') as f:
        f.write(page + '\n')
    with open(os.path.join(out, 'trajectories.json'), 'w', encoding='utf-8') as f:
        f.write('[\n' + ',\n'.join(json.dumps(x, ensure_ascii=False) for x in rows) + '\n]\n')
    print('hosted page: %d trajectories, %d steps; content identical to blind/' % (len(rows), steps_total))


if __name__ == '__main__':
    main(sys.argv[1])
