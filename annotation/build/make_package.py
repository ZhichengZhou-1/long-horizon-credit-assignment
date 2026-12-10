"""Build the blind annotation package from the restored pages (runs on the Mac, stdlib only).

Inputs (private, never handed out):
  private/pool.json       select_pool.py output (which runs exist, which reeval_all sampled)
  private/restored.jsonl  restore_pages.py output (pages the agent saw, checked against the log)
Outputs:
  blind/    the ONLY folder that goes to the annotators: index.html (instructions + list),
            trajectories/T01.html ..., labels_template.csv, INSTRUCTIONS_{zh,en}.md
  private/  key.csv (anon_id -> idx, k, group, ...), selection.json

Selection: every failed run of the reeval_all sample (30 flip + 10 noflip under GT_3), --n-success of
the 8 success controls and --n-extra of the 83 unsampled failed runs of solvable goals, both drawn
uniformly with --seed; the 50 runs are then shuffled with the same generator -> T01..T50.
The trajectory pages show only the goal, the pages, the agent's reasoning and actions: no outcome
(score, success; masked since 2026-12-01, annotators judge it and fill in judged_outcome), no idx / k,
no replay or method output.

Usage: python3 make_package.py [--n-success 5 --n-extra 5 --seed 20261129]
"""
import argparse
import csv
import html
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # annotation/
BLIND = os.path.join(ROOT, 'blind')
PRIVATE = os.path.join(ROOT, 'private')
MAX_STEPS = 15
LONG_PART = 2000  # characters of one page element shown before it is cut
TEMPLATE_COLUMNS = ['anon_id', 'judged_outcome', 'decisive_step', 'confidence', 'notes']

ASIN = re.compile(r'^[A-Za-z0-9]{10}$')
PRICE = re.compile(r'^\$[\d,.]+( to \$[\d,.]+)?$')

CSS = """
:root { --bg:#fbfbfa; --fg:#1d1d1f; --muted:#6b6b70; --card:#ffffff; --line:#dcdcde; --page:#f4f5f7;
        --btn:#e8eefc; --btnline:#9db3e6; --act:#0b5cad; --warn:#9a3b00; --goal:#fff7e0; --goalline:#e6c35c; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#18181a; --fg:#e8e8ea; --muted:#a0a0a8; --card:#222226; --line:#3a3a40; --page:#1d1e22;
          --btn:#22304d; --btnline:#4d6aa8; --act:#8fc1ff; --warn:#ffb37a; --goal:#2d2716; --goalline:#7a6326; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 -apple-system, "Segoe UI", Helvetica, Arial,
       "PingFang SC", "Microsoft YaHei", sans-serif; }
main { max-width: 900px; margin: 0 auto; padding: 16px; }
a { color: var(--act); }
h1 { font-size: 24px; margin: 8px 0 12px; }
h2 { font-size: 17px; margin: 0 0 8px; }
.nav { font-size: 14px; color: var(--muted); display:flex; gap:14px; flex-wrap:wrap; }
.goal { background: var(--goal); border: 1px solid var(--goalline); border-radius: 8px; padding: 10px 12px; margin: 10px 0; }
.step { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; margin: 16px 0; }
.lbl { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin: 10px 0 4px; }
.page { background: var(--page); border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px;
        font-size: 14px; }
.page div { padding: 1px 0; overflow-wrap: anywhere; }
.page .hdr { color: var(--muted); font-style: italic; }
.page .prod { display: grid; grid-template-columns: max-content 1fr max-content; gap: 8px; align-items: baseline;
              padding: 3px 0; border-bottom: 1px dashed var(--line); }
.page .prod .price { color: var(--muted); white-space: nowrap; }
.b { display: inline-block; background: var(--btn); border: 1px solid var(--btnline); border-radius: 4px;
     padding: 0 6px; font-size: 13px; }
.cut { color: var(--muted); font-style: italic; }
.think { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 14px; }
.action { margin-top: 8px; font-size: 15px; }
.action code { color: var(--act); font-weight: 600; font-size: 15px; overflow-wrap: anywhere; }
.note { color: var(--warn); font-size: 14px; margin-top: 4px; }
.raw { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 13px; color: var(--muted); }
.end { border-top: 2px solid var(--line); margin-top: 20px; padding-top: 10px; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; }
table.list { border-collapse: collapse; margin: 8px 0 24px; }
table.list td, table.list th { border-bottom: 1px solid var(--line); padding: 4px 14px 4px 0; text-align: left; }
.instr { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 4px 16px; margin: 12px 0; }
.instr blockquote { border-left: 3px solid var(--goalline); margin: 8px 0; padding: 2px 12px; }
details > summary { cursor: pointer; font-weight: 600; padding: 8px 0; }
"""


def esc(s):
    return html.escape(str(s), quote=True)


# ---------------------------------------------------------------- selection

def select(pool, restored, n_success, n_extra, seed):
    rng = random.Random(seed)
    groups = []
    for key in pool['sampled']['flip']:
        groups.append((tuple(key), 'core_flip'))
    for key in pool['sampled']['noflip']:
        groups.append((tuple(key), 'core_noflip'))
    success = [tuple(x) for x in pool['sampled']['success']]
    for key in sorted(rng.sample(success, n_success)):
        groups.append((key, 'success_control'))
    extra = [(i, k) for i, k, _ in pool['unsampled_failed']]
    for key in sorted(rng.sample(extra, n_extra)):
        groups.append((key, 'extra_failed'))
    rng.shuffle(groups)
    gt3 = {(i, k): s for i, k, s in pool['unsampled_failed']}
    for s in ('flip', 'noflip'):
        for key in pool['sampled'][s]:
            gt3[tuple(key)] = s
    missing = [key for key, _ in groups if key not in restored]
    assert not missing, 'not restored: %s' % missing
    return [{'anon_id': 'T%02d' % (j + 1), 'idx': key[0], 'k': key[1], 'group': g,
             'gt3_stratum': gt3.get(key, ''), 'n_steps': restored[key]['n_steps'],
             'reward': restored[key]['reward'], 'won': restored[key]['won'], 'bought': restored[key]['done'],
             'restore_ok': restored[key]['all_ok']} for j, (key, g) in enumerate(groups)]


# ---------------------------------------------------------------- page rendering

def button(text):
    return '<span class="b">%s</span>' % esc(text)


NAV = {'back to search', '< prev', 'next >', 'description', 'features', 'reviews', 'buy now', 'search'}


def render_page(parts, clickables):
    """One observation (its [SEP] parts, in order) as HTML; clickable elements are drawn as buttons.
    Layout only, no content is added or dropped: search results (ASIN, title, price) one product per
    row; an option name followed by its clickable values on one line; runs of buttons on one line."""
    click = {c.lower() for c in clickables}

    def is_triple(i):
        return (ASIN.match(parts[i]) and parts[i].lower() in click and i + 2 < len(parts)
                and PRICE.match(parts[i + 2].strip()))

    out, i = [], 0
    while i < len(parts):
        p = parts[i]
        if is_triple(i):
            out.append('<div class="prod">%s<span>%s</span><span class="price">%s</span></div>'
                       % (button(p), esc(parts[i + 1]), esc(parts[i + 2])))
            i += 3
            continue
        if p.lower() in click:  # a run of buttons
            j = i
            while j < len(parts) and parts[j].lower() in click and not is_triple(j):
                j += 1
            out.append('<div>%s</div>' % ' '.join(button(x) for x in parts[i:j]))
            i = j
            continue
        j = i + 1  # option name followed by its values
        while j < len(parts) and parts[j].lower() in click and parts[j].lower() not in NAV and not is_triple(j):
            j += 1
        if j > i + 1 and len(p) <= 40:
            out.append('<div>%s: %s</div>' % (esc(p), ' '.join(button(x) for x in parts[i + 1:j])))
            i = j
            continue
        if re.match(r'^Page \d+ \(Total results: \d+\)$', p):
            out.append('<div class="hdr">%s</div>' % esc(p))
        elif len(p) > LONG_PART:
            out.append('<div>%s <span class="cut">[... %d more characters not shown]</span></div>'
                       % (esc(p[:LONG_PART]), len(p) - LONG_PART))
        else:
            out.append('<div>%s</div>' % esc(p))
        i += 1
    return '\n'.join(out)


def split_response(text):
    """Agent output -> (reasoning, raw action text or None)."""
    m = re.search(r'<think>(.*?)</think>', text, re.S)
    think = m.group(1).strip() if m else None
    a = re.search(r'<action>(.*?)</action>', text, re.S | re.I)
    return think, (a.group(1).strip() if a else None)


def action_note(step, nxt):
    """What the environment did with the action, when it did nothing (shown under the action).

    The environment executes the action string extracted from the output whatever verl-agent's format
    flag `valid` says (it is False e.g. without a <think> block or with Chinese characters), so the
    note depends only on whether the string is an action available on this page. Where a next step
    exists, the claim "nothing happened" is checked: the next page must be identical."""
    a = step['action']
    m = re.match(r'^(search|click)\[(.*)\]$', a, re.S)
    if not step['response'].strip():
        note = 'The agent produced no output at this step; nothing happened. / 这一步 agent 没有输出，页面不变。'
    elif not m:
        note = ('No valid action in the output (the environment received <code>%s</code>); nothing happened. '
                '/ 输出里没有有效动作，页面不变。' % esc(a))
    elif m.group(1) == 'search' and not step['avail']['has_search_bar']:
        note = 'There is no search box on this page; nothing happened. / 这个页面没有搜索框，页面不变。'
    elif m.group(1) == 'click' and m.group(2).lower() not in {c.lower() for c in step['avail']['clickables']}:
        note = 'This is not clickable on this page; nothing happened. / 页面上没有这个可点击项，页面不变。'
    else:
        return None
    if nxt is not None:
        assert nxt['page'] == step['page'] and nxt['avail'] == step['avail'], ('page changed after a no-op', a)
    return note


def render_trajectory(entry, r, prev_id, next_id):
    nav = ['<a href="../index.html">All trajectories / 全部轨迹</a>']
    if prev_id:
        nav.append('<a href="%s.html">&larr; %s</a>' % (prev_id, prev_id))
    if next_id:
        nav.append('<a href="%s.html">%s &rarr;</a>' % (next_id, next_id))
    nav = '<div class="nav">%s</div>' % ' '.join(nav)
    return page_shell(entry['anon_id'], '%s\n%s\n%s' % (nav, trajectory_body(entry, r), nav))


def trajectory_body(entry, r):
    """Everything shown for one trajectory (goal, steps, label reminder), without navigation;
    shared by the zip pages and the hosted page (build/make_hosted.py).
    The outcome (score, success, whether / when it bought) is deliberately not shown (user's request,
    2026-12-01): annotators judge it themselves. The episode's last action is shown, the page after it
    (the purchase confirmation with the score) never is."""
    n = len(r['steps'])
    body = ['<h1>%s</h1>' % entry['anon_id'],
            '<div class="goal"><b>Shopping goal / 购物目标:</b> %s</div>' % esc(r['instruction'])]
    for j, s in enumerate(r['steps']):
        nxt = r['steps'][j + 1] if j + 1 < n else None
        think, _ = split_response(s['response'])
        parts = ['<section class="step" id="step%d">' % (j + 1),
                 '<h2>Step %d / %d</h2>' % (j + 1, n),
                 '<div class="lbl">Page the agent saw / 页面</div>',
                 '<div class="page">%s</div>' % render_page(s['page'], s['avail']['clickables'])]
        if think is not None:
            parts += ['<div class="lbl">Agent\'s reasoning / 推理</div>', '<div class="think">%s</div>' % esc(think)]
        else:
            parts += ['<div class="lbl">Agent\'s output, verbatim / 输出原文</div>',
                      '<div class="think">%s</div>' % esc(s['response'])]
        parts.append('<div class="action"><span class="lbl">Action / 动作:</span> <code>%s</code></div>'
                     % esc(s['action'] or '(none)'))
        note = action_note(s, nxt)
        if note:
            parts.append('<div class="note">%s</div>' % note)
        parts.append('</section>')
        body.append('\n'.join(parts))
    body.append('<div class="end">End of the trajectory: pages after the last action are not shown. '
                '/ 轨迹到此结束，最后一个动作之后的页面不显示。</div>')
    body.append('<p>Record your label for <b>%s</b> in your CSV: <code>judged_outcome</code>, '
                '<code>decisive_step</code> (1&ndash;%d or <code>NONE</code>), <code>confidence</code> (1&ndash;3), '
                '<code>notes</code>.<br>在你的 CSV 里填写 <b>%s</b> 这一行：<code>judged_outcome</code>、'
                '<code>decisive_step</code>（1&ndash;%d 或 <code>NONE</code>）、<code>confidence</code>（1&ndash;3）、'
                '<code>notes</code>。</p>' % (entry['anon_id'], n, entry['anon_id'], n))
    return '\n'.join(body)


def page_shell(title, body):
    return ('<!doctype html>\n<html><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>%s</title><style>%s</style></head>\n<body><main>\n%s\n</main></body></html>\n'
            % (esc(title), CSS, body))


# ---------------------------------------------------------------- instructions (tiny Markdown subset)

def md_inline(s):
    s = esc(s)
    s = re.sub(r'`([^`]+)`', r'<code>\1</code>', s)
    return re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', s)


def md_to_html(text):
    out, para, lst = [], [], None

    def flush():
        nonlocal para, lst
        if para:
            out.append('<p>%s</p>' % md_inline(' '.join(para)))
            para = []
        if lst:
            out.append('</%s>' % lst)
            lst = None

    for line in text.split('\n'):
        s = line.strip()
        if not s:
            flush()
            continue
        m = re.match(r'^(#{1,3}) (.*)$', s)
        if m:
            flush()
            level = len(m.group(1)) + 1  # page title is the h1
            out.append('<h%d>%s</h%d>' % (level, md_inline(m.group(2)), level))
            continue
        if s.startswith('> '):
            flush()
            out.append('<blockquote>%s</blockquote>' % md_inline(s[2:]))
            continue
        m = re.match(r'^(-|\d+\.) (.*)$', s)
        if m:
            tag = 'ul' if m.group(1) == '-' else 'ol'
            if para:
                out.append('<p>%s</p>' % md_inline(' '.join(para)))
                para = []
            if lst != tag:
                if lst:
                    out.append('</%s>' % lst)
                out.append('<%s>' % tag)
                lst = tag
            out.append('<li>%s</li>' % md_inline(m.group(2)))
            continue
        if lst and line.startswith('  '):  # continuation of a list item
            out[-1] = out[-1][:-5] + ' ' + md_inline(s) + '</li>'
            continue
        para.append(s)
    flush()
    return '\n'.join(out)


def render_index(entries, steps_total):
    rows = '\n'.join('<tr><td><a href="trajectories/%s.html">%s</a></td><td>%d</td></tr>'
                     % (e['anon_id'], e['anon_id'], e['n_steps']) for e in entries)
    zh = open(os.path.join(BLIND, 'INSTRUCTIONS_zh.md'), encoding='utf-8').read()
    en = open(os.path.join(BLIND, 'INSTRUCTIONS_en.md'), encoding='utf-8').read()
    body = ('<h1>WebShop trajectory annotation / WebShop 轨迹标注</h1>'
            '<p>%d trajectories, %d steps in total. Read the instructions first. '
            '共 %d 条轨迹、%d 步。请先读标注说明。</p>'
            '<details class="instr" open><summary>标注说明（中文）</summary>%s</details>'
            '<details class="instr"><summary>Instructions (English)</summary>%s</details>'
            '<h2>Trajectories / 轨迹</h2><table class="list"><tr><th>ID</th><th>steps / 步数</th></tr>%s</table>'
            % (len(entries), steps_total, len(entries), steps_total,
               md_to_html(zh.split('\n', 1)[1]), md_to_html(en.split('\n', 1)[1]), rows))
    return page_shell('WebShop annotation', body)


# ---------------------------------------------------------------- main

def main(args):
    pool = json.load(open(os.path.join(PRIVATE, 'pool.json')))
    restored = {}
    for line in open(os.path.join(PRIVATE, 'restored.jsonl')):
        r = json.loads(line)
        restored[(r['idx'], r['k'])] = r
    entries = select(pool, restored, args.n_success, args.n_extra, args.seed)
    bad = [e for e in entries if not e['restore_ok']]
    assert not bad, 'restore mismatch: %s' % bad

    os.makedirs(os.path.join(BLIND, 'trajectories'), exist_ok=True)
    ids = [e['anon_id'] for e in entries]
    for j, e in enumerate(entries):
        r = restored[(e['idx'], e['k'])]
        doc = render_trajectory(e, r, ids[j - 1] if j else None, ids[j + 1] if j + 1 < len(ids) else None)
        with open(os.path.join(BLIND, 'trajectories', e['anon_id'] + '.html'), 'w', encoding='utf-8') as f:
            f.write(doc)
    steps_total = sum(e['n_steps'] for e in entries)
    with open(os.path.join(BLIND, 'index.html'), 'w', encoding='utf-8') as f:
        f.write(render_index(entries, steps_total))
    with open(os.path.join(BLIND, 'labels_template.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(TEMPLATE_COLUMNS)
        for e in entries:
            w.writerow([e['anon_id']] + [''] * (len(TEMPLATE_COLUMNS) - 1))

    with open(os.path.join(PRIVATE, 'key.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)
    sel = {'seed': args.seed, 'n_success': args.n_success, 'n_extra': args.n_extra,
           'rule': 'all reeval_all failed runs (30 flip + 10 noflip under GT_3); n_success of the 8 success '
                   'controls and n_extra of the unsampled failed runs of solvable goals, drawn with '
                   'random.Random(seed).sample in that order; then the same generator shuffles the list -> T01..',
           'step_numbering': 'annotators number steps from 1; t = decisive_step - 1',
           'counts': {g: sum(e['group'] == g for e in entries) for g in
                      ('core_flip', 'core_noflip', 'success_control', 'extra_failed')},
           'steps_total': steps_total}
    json.dump(sel, open(os.path.join(PRIVATE, 'selection.json'), 'w'), indent=1)
    print(json.dumps(sel['counts']), 'steps', steps_total)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--n-success', type=int, default=5)
    p.add_argument('--n-extra', type=int, default=5)
    p.add_argument('--seed', type=int, default=20261129)
    main(p.parse_args())
