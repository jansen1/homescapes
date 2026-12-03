"""Behaviour check: sound start, chess progress, quill writing, toggles, teleport validity."""
import sys, subprocess, time, json
from playwright.sync_api import sync_playwright
PORT = 8766
srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '--bind', '127.0.0.1'], cwd='/home/claude/work/site', stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.8)
try:
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--autoplay-policy=no-user-gesture-required"])
        pg = b.new_page(viewport={'width': 1280, 'height': 720})
        logs = []
        pg.on('console', lambda m: logs.append(m.type + ': ' + m.text[:300]) if m.type in ('error',) else None)
        pg.on('pageerror', lambda e: logs.append('pageerror: ' + str(e)[:600]))
        pg.on('requestfailed', lambda r: logs.append('reqfail: ' + r.url))
        pg.goto(f'http://127.0.0.1:{PORT}/emberwick/index.html')
        pg.wait_for_function('window.__ready === true', timeout=120000)
        print('hud buttons:', pg.eval_on_selector_all('.hud button', 'els => els.map(e => e.textContent)'))
        pg.click('#sound'); pg.wait_for_timeout(300)
        if 'off' in pg.inner_text('#sound'): pg.click('#sound')
        pg.wait_for_timeout(1500)
        print('sound btn:', pg.inner_text('#sound'), '| music btn:', pg.inner_text('#music'))
        pg.fill('#vol', '80'); pg.dispatch_event('#vol', 'input'); pg.wait_for_timeout(200)
        print('tp centre ok:', pg.evaluate('window.__tpTest(0.2, 0)'), '| tp into sofa/fire:', pg.evaluate('window.__tpTest(1.0, 0)'), '| tp behind:', pg.evaluate('window.__tpTest(0.3, 3.14)'))
        pg.add_style_tag(content='.hud,.tag{display:none!important}')
        pg.wait_for_timeout(int(sys.argv[1]) * 1000 if len(sys.argv) > 1 else 45000)
        for name, v in [('b_chess', '-1.571,-0.9,2.2,0.45,0,40,0'), ('b_desk', '-2.356,-0.75,2.75,2.75,0,45,0'), ('b_ship', '1.571,0.25,-2.6,0.0,0,45,0'), ('b_paint', '-2.356,0.25,2.0,2.0,0,60,0'), ('b_cat', '-1.2,-0.55,-0.6,-2.9,0,38,0'), ('b_up', '0,0.9,0,1.0,0,90,0')]:
            a = v.split(','); pg.evaluate(f'window.__setView({a[0]},{a[1]},{a[2]},{a[3]},{a[4]},{a[5]},{a[6]})'); pg.wait_for_timeout(1200)
            pg.screenshot(path=f'/home/claude/work/build/prev/{name}.jpg', type='jpeg', quality=88)
        for l in logs[:15]: print(l)
        b.close()
finally:
    srv.terminate()
