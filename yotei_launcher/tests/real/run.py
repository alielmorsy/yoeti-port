# The real program with a stand-in emulator: start, memory, Play, rest while playing, coming back, failure, closing. About a minute.
# Do not click into its window meanwhile. It must be on the screen: outside, Windows may not draw it.
# usage: run.py <launcher exe> <output folder, emptied where needed>     Ends with 75 when a build or game runs: the stand-in's name would stop emulator builds.
import ctypes, json, math, os, pathlib, shutil, subprocess, sys, time
import psutil, win32gui, win32con, win32ui, win32process
from PIL import Image, ImageDraw
ctypes.windll.shcore.SetProcessDpiAwareness(2)
u = ctypes.windll.user32
app, out = sys.argv[1], pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
root = out.resolve() / 'root'; shutil.rmtree(root, ignore_errors=True)
def stand_in(exe, *more):
    exe.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([os.environ['WINDIR'] + r'\Microsoft.NET\Framework64\v4.0.30319\csc.exe', '/nologo', *more, '/out:' + str(exe), str(pathlib.Path(__file__).with_name('Fake.cs'))], check=True)
stand_in(root / 'versions/9.9.9/kyty_emulator.exe', '/define:MODERN'); stand_in(root / 'kyty_emulator.exe')
(root / 'game/mine/sce_sys').mkdir(parents=True); (root / 'game/mine/eboot.bin').touch()
def picture(name, w, h):
    # Stands in for the game's pictures: hills under a sun.
    im = Image.new('RGB', (w, h), (196, 212, 218)); d = ImageDraw.Draw(im); d.ellipse((w * .7, h * .12, w * .7 + h * .2, h * .32), fill=(236, 120, 84))
    for i, c in enumerate(((132, 160, 168), (84, 122, 130), (38, 66, 78))): d.polygon([(0, h)] + [(x, h * (.55 + .14 * i) - h * .1 * math.sin(x / w * (5 + i) + i * 2)) for x in range(0, w + 8, 8)] + [(w, h)], fill=c)
    im.save(root / 'game/mine/sce_sys' / name)
picture('pic0.png', 1920, 1080); picture('icon0.png', 256, 256)
(root / 'game/mine/sce_sys/param.json').write_text('{"titleId":"PPSA26344","contentVersion":"01.512.000"}')
t0 = time.time(); bad = []
def say(*a): print('%5.1f' % (time.time() - t0), *a, flush=True)
def check(ok, what): say('ok  ' if ok else 'FAIL', what); ok or bad.append(what)
def busy(): return [p.info['name'] for p in psutil.process_iter(['name']) if (p.info['name'] or '').lower().startswith(('kyty_emulator', 'ninja', 'clang-cl', 'yotei launcher', 'yoteilauncher'))]
if busy(): print('LATER:', busy()); sys.exit(75)
def wait(test, limit):
    end = time.time() + limit
    while time.time() < end:
        r = test()
        if r: return r
        time.sleep(.05)
def window(pid):
    found = []
    def each(h, _):
        if win32process.GetWindowThreadProcessId(h)[1] == pid and win32gui.IsWindowVisible(h) and win32gui.GetWindowText(h) == 'Yōtei Launcher': found.append(h)
    win32gui.EnumWindows(each, None); return found[0] if found else None
def shot(h, name):
    x, y, r, b = win32gui.GetClientRect(h); dc = win32gui.GetDC(h); src = win32ui.CreateDCFromHandle(dc); mem = src.CreateCompatibleDC(); bmp = win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(src, r, b); mem.SelectObject(bmp); u.PrintWindow(h, mem.GetSafeHdc(), 3)
    Image.frombuffer('RGB', (r, b), bmp.GetBitmapBits(True), 'raw', 'BGRX', 0, 1).save(out / (name + '.png')); win32gui.ReleaseDC(h, dc)
def play(h):
    # The yellow Play button on the left, wherever the text above it leaves it: a height inside it, or None.
    shot(h, 'now'); s = u.GetDpiForWindow(h) / 96; im = Image.open(out / 'now.png')
    rows = [y for y in range(int(200 * s), im.height) if yellow(im.getpixel((int(75 * s), y)))] if im.width > 75 * s else []
    return round(rows[-1] / s) - 30 if len(rows) > 30 * s else None # from below: links above have a yellow line too
def yellow(c): return c[0] > 220 and 160 < c[1] < 210 and c[2] < 90
def bar(file):
    # A thin dark upright line where the left part of the Play page ends.
    g = Image.open(file).convert('L'); w, h = g.size; rows = range(100, h - 150, 10)
    return any(sum(g.getpixel((x, y)) + 25 < min(g.getpixel((x - 4, y)), g.getpixel((x + 4, y))) for y in rows) > len(rows) / 6 for x in range(int(w * .62) - 15, int(w * .62) + 15))
def soon(test, what):
    t = time.time(); r = wait(test, 3); check(r and time.time() - t < .6, '%s after %.2f s' % (what, time.time() - t))
def click(h, x, y):
    s = u.GetDpiForWindow(h) / 96; at = int(y * s) << 16 | int(x * s)
    for m, w in ((win32con.WM_MOUSEMOVE, 0), (win32con.WM_LBUTTONDOWN, 1), (win32con.WM_LBUTTONUP, 0)): win32gui.PostMessage(h, m, w, at); time.sleep(.05)
def gpu(pid):
    t = subprocess.run(['powershell', '-NoProfile', '-Command', r"(Get-Counter '\GPU Process Memory(pid_%d_*)\Dedicated Usage' -EA SilentlyContinue).CounterSamples|%%{$_.CookedValue}" % pid], capture_output=True, text=True).stdout
    return sum(float(x) for x in t.split())
def measure(p, name):
    a = sum(p.cpu_times()[:2]); use = []
    for _ in range(5): use.append('%.1f' % (p.memory_info().wset / 2**20)); time.sleep(1)
    a = sum(p.cpu_times()[:2]) - a; m = p.memory_info()
    say('MEASURE %-5s private %.1f MB, in use %.1f MB (each second: %s), processor %.0f ms in 5 s, card %.1f MB' % (name, m.private / 2**20, m.wset / 2**20, ' '.join(use), a * 1000, gpu(p.pid) / 2**20))
def plan(secs, code): (root / 'plan.txt').write_text('%d %d' % (secs, code))
def given():
    text = lambda n: (root / n).read_text()
    return text('got.txt').split('\n')[:-1], text('got_env.txt').split('|'), json.loads((root / 'config.json').read_text('utf-8'))
(root / 'config.json').write_text(json.dumps({'mine': 1, 'game': {'userName': 'Atsu'}, 'launcher': {'backup': False, 'checkUpdates': False}}))
p = subprocess.Popen([app], env=dict(os.environ, YOTEI_LAUNCHER_DATA=str(root))); me = psutil.Process(p.pid)
try:
    h = wait(lambda: window(p.pid), 10); check(h, 'window is there after %.2f s' % (time.time() - t0)); time.sleep(1.5); shot(h, 'start')
    measure(me, 'open')
    plan(13, 0); click(h, 113, play(h)); time.sleep(.7); shot(h, 'leaves')
    check(wait(lambda: win32gui.IsIconic(h), 6), 'minimized while playing'); time.sleep(1.5); measure(me, 'play')
    args, env, config = given()
    check(args == [] and env[0] == '' and pathlib.Path(env[1]) == root, 'an emulator with a version gets nothing but the folder: %s %s' % (args, env))
    check(config['game']['folder'] == 'game/mine' and config['game']['userName'] == 'Atsu' and config['mine'] == 1 and config['shaders']['threads'] == 8, 'config.json is filled and keeps what was there')
    check(json.loads((root / 'game_patch.json').read_text('utf-8'))['id'] == 'PPSA26344', 'game_patch.json')
    check(wait(lambda: not win32gui.IsIconic(h), 14), 'came back after the game'); soon(lambda: play(h), 'Play is ready again'); shot(h, 'back')
    right = lambda n: Image.open(out / (n + '.png')).crop((700, 100, 1200, 700)).tobytes()
    check(right('back') == right('start'), 'the picture is back')
    # Maximized from outside the launcher, then a game: it must come back maximized, and its own button must still work.
    win32gui.ShowWindow(h, win32con.SW_MAXIMIZE); time.sleep(.8); shot(h, 'maximized')
    check(not bar(out / 'maximized.png'), 'no scroll bar when maximized')
    # An edit by hand while the launcher is open: the old emulator.
    config['launcher']['emulator'] = 'kyty_emulator.exe'; (root / 'config.json').write_text(json.dumps(config))
    plan(5, 0); big = play(h); click(h, 121, big)
    check(wait(lambda: win32gui.IsIconic(h), 6), 'minimized from maximized'); wait(lambda: not win32gui.IsIconic(h), 8); time.sleep(.8)
    args, env, _ = given()
    check(args[:2] == ['--game', str(root / 'game' / 'mine')] and '--auto-pause-on-compile' in args and env[0] == '8' and pathlib.Path(env[1]) == root, 'one without gets the command line: %d words, %s' % (len(args), env))
    zoomed = lambda: win32gui.GetWindowPlacement(h)[1] == win32con.SW_SHOWMAXIMIZED
    check(zoomed(), 'comes back maximized'); width = win32gui.GetClientRect(h)[2] / (u.GetDpiForWindow(h) / 96); click(h, width - 8 - 46 * 1.5, 30); time.sleep(.6)
    check(not zoomed(), 'its own button makes it smaller at once'); soon(lambda: play(h) not in (None, big), 'and draws itself new'); shot(h, 'smaller')
    plan(1, 3); click(h, 113, play(h)); time.sleep(2.6); shot(h, 'failed'); check(not win32gui.IsIconic(h), 'stays open when the game fails at once')
    win32gui.PostMessage(h, win32con.WM_CLOSE, 0, 0)
    try: check(p.wait(5) == 0, 'closed, exit code %d' % p.returncode)
    except subprocess.TimeoutExpired: check(False, 'closes')
finally:
    if p.poll() is None: p.kill()
print('FAILED: ' + ', '.join(bad) if bad else 'run OK'); sys.exit(bool(bad))
