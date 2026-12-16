"""Build index.html: the whole course in one file, with every script, KaTeX, highlight.js and font inlined.

Edit dev.html (page shell and styles) or js/*.js (content), then run:  python build.py
The result needs no internet, so it also works offline and with ad blockers such as Brave Shields.
"""
import base64, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parent
V = ROOT / 'vendor'


def b64(p):
    return base64.b64encode(p.read_bytes()).decode()


def script(js):
    return '<script>\n' + js.replace('</script', '<\\/script') + '\n</script>'


html = (ROOT / 'dev.html').read_text(encoding='utf-8')

# 1. course scripts
out = re.sub(r'<script src="(js/[^"]+)"></script>',
             lambda m: script((ROOT / m.group(1)).read_text(encoding='utf-8')), html)

# 2. web fonts
FACES = [('Atkinson Hyperlegible', 'atkinson-hyperlegible-latin-400-normal', 400, 'normal'),
         ('Atkinson Hyperlegible', 'atkinson-hyperlegible-latin-700-normal', 700, 'normal'),
         ('Atkinson Hyperlegible', 'atkinson-hyperlegible-latin-400-italic', 400, 'italic'),
         ('Source Serif 4', 'source-serif-4-latin-600-normal', 600, 'normal'),
         ('Source Serif 4', 'source-serif-4-latin-700-normal', 700, 'normal'),
         ('JetBrains Mono', 'jetbrains-mono-latin-400-normal', 400, 'normal'),
         ('JetBrains Mono', 'jetbrains-mono-latin-600-normal', 600, 'normal')]
css = ''.join(f'@font-face{{font-family:"{fam}";font-style:{st};font-weight:{w};font-display:swap;'
              f'src:url(data:font/woff2;base64,{b64(V / "fonts" / (f + ".woff2"))}) format("woff2")}}\n'
              for fam, f, w, st in FACES)
out = re.sub(r'<link rel="preconnect"[^>]*>\s*', '', out)
out = re.sub(r'<link href="https://fonts\.googleapis\.com[^>]*>', lambda m: '<style>\n' + css + '</style>', out)

# 3. KaTeX stylesheet with its fonts (woff2 only)
kcss = (V / 'katex/katex.min.css').read_text(encoding='utf-8')
kcss = re.sub(r'src:url\(fonts/([^.]+)\.woff2\) format\("woff2"\)[^;}]*',
              lambda m: f'src:url(data:font/woff2;base64,{b64(V / "katex/fonts" / (m.group(1) + ".woff2"))}) format("woff2")', kcss)
assert 'fonts/' not in kcss
out = re.sub(r'<link rel="stylesheet" href="https://cdnjs[^"]*katex\.min\.css">', lambda m: '<style>\n' + kcss + '\n</style>', out)

# 4. libraries
for url, path in {'KaTeX/0.16.9/katex.min.js': 'katex/katex.min.js',
                  'KaTeX/0.16.9/contrib/auto-render.min.js': 'katex/contrib/auto-render.min.js',
                  'highlight.js/11.9.0/highlight.min.js': 'hljs/highlight.min.js'}.items():
    tag = f'<script src="https://cdnjs.cloudflare.com/ajax/libs/{url}"></script>'
    assert tag in out, tag
    out = out.replace(tag, script((V / path).read_text(encoding='utf-8')))

assert 'https://cdnjs' not in out and 'googleapis' not in out, 'an external resource is left'
out = out.replace('check that the js folder sits next to this page', 'try reloading the page')
(ROOT / 'index.html').write_text(out, encoding='utf-8')
print(f'index.html written ({len(out) / 1e6:.2f} MB)')
