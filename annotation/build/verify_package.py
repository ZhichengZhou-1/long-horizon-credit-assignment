"""Check the blind package against the private data, and scan it for anything that could unblind it.

1. every trajectory page shows the right run: goal text, number of steps, every action in order,
   every page element in order; nothing else from the run (no idx / k)
2. no outcome anywhere outside the instructions: the trajectory pages, minus the WebShop page text and
   the agent's own words, and index.html, minus the instructions, contain no outcome words (score,
   success, failure, bought, purchase, result, reward, 得分, 成功, 失败, 购买, 结果 ...) and not the run's score
3. labels_template.csv: header and T01..T50, cells empty
4. blind/ holds only the expected files; no external links or resources
5. leak scan: words from the replay study (flip, regret, GT, strata, method names, paths, ...) are
   listed with their context so they can be told apart from shop text such as "flip flops"
Usage: python3 verify_package.py [HOSTED_DIR]   (HOSTED_DIR: make_hosted.py output, checked with 2.)
"""
import sys
import csv
import html
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BLIND = os.path.join(ROOT, 'blind')
PRIVATE = os.path.join(ROOT, 'private')
LEAK = re.compile(r'flip|regret|gt_?all|gt_?3|ground truth|reeval|q_table|branch|strat|core_|success_control|'
                  r'extra_failed|premise|hcapo|rudder|replay|counterfactual|\bidx\b|zaratan|scratch|cmsc|zzhou|'
                  r'umd\.edu|lhca|sample\.json|credit|seed|intervention', re.I)
OUTCOME = re.compile(r'score|success|fail|bought|purchas|result|reward|won\b|thank you|得分|分数|成功|失败|购买|买到|'
                     r'结果|成败', re.I)
TEMPLATE_COLUMNS = ['anon_id', 'judged_outcome', 'decisive_step', 'confidence', 'notes']


def chrome_text(doc):
    """Text of a trajectory page or index that we wrote ourselves: without the WebShop page text, the
    agent's own output, the instructions and the stylesheet (those may use outcome words legitimately)."""
    doc = re.sub(r'<style>.*?</style>|<script>.*?</script>', ' ', doc, flags=re.S)
    doc = re.sub(r'<div class="page">.*?</div>\n(?=<div class="lbl">)', ' ', doc, flags=re.S)
    doc = re.sub(r'<div class="think">.*?</div>', ' ', doc, flags=re.S)
    doc = re.sub(r'<details class="instr".*?</details>', ' ', doc, flags=re.S)
    return text_of(doc)


def outcome_hits(doc, r=None):
    text = chrome_text(doc)
    hits = [' '.join(text[max(0, m.start() - 40):m.end() + 30].split()) for m in OUTCOME.finditer(text)]
    if r is not None and r['reward'] not in (0.0, 1.0):
        hits += ['score value %s' % v for v in ('%.3f' % r['reward'], '%.2f' % r['reward'], str(r['reward']))
                 if v in text]
    return hits


def text_of(fragment):
    return html.unescape(re.sub(r'<[^>]+>', ' ', fragment))


def check_page(doc, entry, r):
    errors = []
    if html.escape(r['instruction'], quote=True) not in doc:
        errors.append('goal text')
    sections = re.findall(r'<section class="step" id="step(\d+)">(.*?)</section>', doc, re.S)
    if [int(s) for s, _ in sections] != list(range(1, r['n_steps'] + 1)):
        errors.append('step sections %d vs %d' % (len(sections), r['n_steps']))
    for (num, sec), s in zip(sections, r['steps']):
        m = re.search(r'<div class="page">(.*?)</div>\n<div class="lbl">', sec, re.S)
        page_text = text_of(m.group(1)) if m else ''
        pos = 0
        for part in s['page']:  # every element, in order
            shown = part if len(part) <= 2000 else part[:2000]
            k = page_text.find(shown, pos)
            if k < 0:
                errors.append('step %s page element missing: %r' % (num, part[:60]))
                break
            pos = k + len(shown)
        a = re.search(r'<span class="lbl">Action / 动作:</span> <code>(.*?)</code>', sec, re.S)
        if not a or html.unescape(a.group(1)) != (s['action'] or '(none)'):
            errors.append('step %s action' % num)
        if html.escape(s['response'].strip()[:200], quote=True)[:100] not in sec and s['response'].strip():
            if not re.search(r'<think>', s['response']):
                errors.append('step %s output text' % num)
    hits = outcome_hits(doc, r)
    if hits:
        errors.append('outcome shown: %s' % hits[:3])
    return errors


def main():
    key = list(csv.DictReader(open(os.path.join(PRIVATE, 'key.csv'))))
    restored = {}
    for line in open(os.path.join(PRIVATE, 'restored.jsonl')):
        r = json.loads(line)
        restored[(r['idx'], r['k'])] = r
    problems = 0

    # 1. pages
    for e in key:
        r = restored[(int(e['idx']), int(e['k']))]
        doc = open(os.path.join(BLIND, 'trajectories', e['anon_id'] + '.html'), encoding='utf-8').read()
        errs = check_page(doc, e, r)
        if errs:
            problems += 1
            print(e['anon_id'], errs)
    print('1. pages: %d/%d match their run and show no outcome' % (len(key) - problems, len(key)))

    # 2. no outcome on the index pages (trajectory pages: checked in 1.)
    index_hits = outcome_hits(open(os.path.join(BLIND, 'index.html'), encoding='utf-8').read())
    print('2. no outcome words outside the instructions: index.html %s' % (index_hits or 'ok'))
    if len(sys.argv) > 1:  # hosted page: its index, and every trajectory it serves
        hosted = sys.argv[1]
        page = open(os.path.join(hosted, 'index.html'), encoding='utf-8').read()
        by_id = {e['anon_id']: restored[(int(e['idx']), int(e['k']))] for e in key}
        frags = json.load(open(os.path.join(hosted, 'trajectories.json'), encoding='utf-8'))
        frag_hits = [(t['id'], h) for t in frags for h in outcome_hits(t['html'], by_id[t['id']])]
        print('   hosted index.html %s; hosted trajectories (%d) %s'
              % (outcome_hits(page) or 'ok', len(frags), frag_hits or 'ok'))

    # 3. template
    rows = list(csv.reader(open(os.path.join(BLIND, 'labels_template.csv'), encoding='utf-8-sig')))
    ok = rows[0] == TEMPLATE_COLUMNS and [x[0] for x in rows[1:]] == ['T%02d' % i for i in range(1, 51)] and \
        all(x[1:] == [''] * (len(TEMPLATE_COLUMNS) - 1) for x in rows[1:])
    print('3. labels_template.csv: %s (%d rows, columns %s)' % ('ok' if ok else 'WRONG', len(rows) - 1, rows[0]))

    # 4. files and external references
    files = sorted(os.path.relpath(os.path.join(d, f), BLIND) for d, _, fs in os.walk(BLIND) for f in fs)
    expected = sorted(['INSTRUCTIONS_en.md', 'INSTRUCTIONS_zh.md', 'index.html', 'labels_template.csv'] +
                      ['trajectories/T%02d.html' % i for i in range(1, 51)])
    print('4. files: %s' % ('exactly the expected %d' % len(files) if files == expected else
                            'UNEXPECTED %s' % sorted(set(files) ^ set(expected))))
    ext = [(f, m.group(0)) for f in files for m in re.finditer(r'(?:src|href)="(?:https?:)?//[^"]+"|url\(',
                                                               open(os.path.join(BLIND, f), encoding='utf-8-sig').read())]
    print('   external links/resources: %s' % (ext or 'none'))

    # 5. leak scan
    hits = []
    for f in files:
        text = open(os.path.join(BLIND, f), encoding='utf-8-sig').read()
        if f.endswith('.html'):
            text = text_of(text)
        for m in LEAK.finditer(text):
            hits.append((f, m.group(0), ' '.join(text[max(0, m.start() - 50):m.end() + 40].split())))
    print('5. leak-scan hits: %d' % len(hits))
    for h in hits:
        print('   %-26s %-14s ...%s...' % h)


if __name__ == '__main__':
    main()
