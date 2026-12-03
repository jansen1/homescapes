"""Screenshot the page from a list of views.  usage: python3 shot.py name:yaw,pitch,x,z,day,fov[,snow] ...   (yaw/pitch radians)"""
import sys, subprocess, time, json
from playwright.sync_api import sync_playwright
PORT = 8765
srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '--bind', '127.0.0.1'], cwd='/home/claude/work/site', stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.8)
W, H = 1280, 720
try:
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--autoplay-policy=no-user-gesture-required"])
        pg = b.new_page(viewport={'width': W, 'height': H})
        logs = []
        pg.on('console', lambda m: logs.append(m.type + ': ' + m.text[:400]) if m.type in ('error', 'warning') else None)
        pg.on('pageerror', lambda e: logs.append('pageerror: ' + str(e)[:600]))
        pg.goto(f'http://127.0.0.1:{PORT}/emberwick/index.html')
        try: pg.wait_for_function('window.__ready === true', timeout=90000)
        except Exception as e: print('NOT READY', pg.inner_text('#loadText'));
        for l in logs[:12]: print(l)
        pg.add_style_tag(content='.hud,.tag{display:none!important}')
        for arg in sys.argv[1:]:
            name, v = arg.split(':'); v = [float(x) for x in v.split(',')]
            while len(v) < 6: v.append(0)
            snow = 'undefined' if len(v) < 7 else str(int(v[6]))
            pg.evaluate(f'window.__setView({v[0]},{v[1]},{v[2]},{v[3]},{int(v[4])},{v[5] or 72},{snow})')
            pg.wait_for_timeout(1500)
            pg.screenshot(path=f'/home/claude/work/build/prev/{name}.jpg', type='jpeg', quality=88)
        print('info', json.dumps(pg.evaluate('window.__info ? window.__info() : null')))
        for l in logs[12:20]: print(l)
        b.close()
finally:
    srv.terminate()
