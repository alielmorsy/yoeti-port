"""Writes the 1440p + performance --game-patch files. Offsets are eboot virtual addresses."""
import json, os, struct

ROW0 = 0x1F9BFC0  # {int, float LOD scale, int sun shadow views added, float small-caster cull, int}


def mod(name, *writes):
    return {'name': name, 'memory': [
        {'offset': f'{va:X}', 'off': off.hex().upper(), 'on': on.hex().upper()} for va, off, on in writes]}


# One field per write: the loader copies whole writes, so mods sharing bytes would undo each other.
lock = mod('Lock render size at 2560x1440', (0xD5E33C, bytes.fromhex('8b8b48783200'), bytes.fromhex('b90a00000090')))
lod = lambda v: mod(f'LOD scale {v}', (ROW0 + 4, struct.pack('<f', 1), struct.pack('<f', v)))
sun = lambda n: mod(f'Sun shadows: {n} views instead of 4', (ROW0 + 8, bytes(4), struct.pack('<i', n - 4)))
casters = mod('Very small objects cast no shadow (0.05)', (ROW0 + 12, bytes(4), struct.pack('<f', 0.05)))
lamps = mod('Lamp shadows: at most 2 instead of 8',
            (0x1346B8C, bytes.fromhex('41bf0800000083f808'), bytes.fromhex('41bf0200000083f802')))

CREDIT = ('Based on github.com/Erlou93/KytyPS5-Yotei (GPL-2.0, author Erlou), commit '
          'aa70b0edd6bdc3ec0ccba5de708760ce2ddd10b2, src/launcher/mods/PPSA26344.json: ')
FILES = {
    'res1440-level4.json': ([lock, lod(0.7), sun(3)], 'render1080 (index changed), ladder4 values in row 0, sun3'),
    'res1440-lod04.json': ([lock, lod(0.4)], 'render1080 (index changed), lod04'),
    'res1440-strong.json': ([lock, lod(0.2), sun(2), casters, lamps],
                            'render1080 (index changed), ladder11 values in row 0, cull005, local2'),
}
for name, (mods, source) in FILES.items():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), 'x', newline='\n') as f:
        json.dump({'name': 'Ghost of Yotei', 'id': 'PPSA26344', 'version': '01.512.000',
                   'process': 'eboot.bin', 'credits': CREDIT + source, 'mods': mods}, f, indent=2)
        f.write('\n')
