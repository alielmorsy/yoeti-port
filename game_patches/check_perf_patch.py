"""Self-check: python -I check_perf_patch.py <eboot.bin> <patch.json>...  Read only, standard library."""
import json, struct, sys

ROW0 = 0x1F9BFC0
# LOD scale, sun shadow views added, small-caster cull, lamp shadow maps
EXPECT = {'res1440-level4.json': (0.7, -1, 0.0, 8), 'res1440-lod04.json': (0.4, 0, 0.0, 8),
          'res1440-strong.json': (0.2, -2, 0.05, 2)}


def load(path):
    """Maps each PT_LOAD through its SELF data segment, as Elf64::LoadSegment does."""
    d = open(path, 'rb').read()
    count = struct.unpack_from('<H', d, 0x18)[0]
    segs = [struct.unpack_from('<4Q', d, 0x20 + i * 32) for i in range(count)]
    elf = 0x20 + count * 32
    assert d[elf:elf + 4] == b'\x7fELF'
    phoff, phnum = struct.unpack_from('<Q', d, elf + 32)[0], struct.unpack_from('<H', d, elf + 56)[0]
    out = []
    for i in range(phnum):
        p_type, _, _, va, _, size = struct.unpack_from('<IIQQQQ', d, elf + phoff + i * 56)
        if p_type == 1:
            off = next(s[1] for s in segs if s[0] & 0x800 and (s[0] >> 20) & 0xFFF == i)
            out.append((va, d[off:off + size]))
    return out


image = load(sys.argv[1])
read = lambda va, n: next(b[va - v:va - v + n] for v, b in image if v <= va < v + len(b))
for path in sys.argv[2:]:
    name = path.replace('\\', '/').rsplit('/', 1)[-1]
    plan = json.load(open(path))
    assert (plan['id'], plan['version'], plan['process']) == ('PPSA26344', '01.512.000', 'eboot.bin')
    writes = [(int(e['offset'], 16), bytes.fromhex(e['off']), bytes.fromhex(e['on']))
              for m in plan['mods'] if m.get('enabled', True) for e in m['memory']]
    for va, off, on in writes:
        assert len(off) == len(on) and off != on and read(va, len(off)) == off, f'original bytes differ at {va:#x}'
    spans = sorted((va, va + len(off)) for va, off, _ in writes)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), 'writes overlap'
    # The loader finds the module by the first write, so it must be non-zero and unique.
    anchor = writes[0][1]
    assert any(anchor) and sum(b.count(anchor) for _, b in image) == 1, 'anchor is not unique'

    def patched(va, n):
        data = bytearray(read(va, n))
        for wva, _, on in writes:
            for i, byte in enumerate(on):
                if va <= wva + i < va + n:
                    data[wva + i - va] = byte
        return bytes(data)

    code = patched(0xD5E33C, 6)
    assert code == bytes.fromhex('b90a00000090') and struct.unpack('<II', read(0x1A785E0 + 80, 8)) == (2560, 1440)
    first, lod, sun, cull, last = struct.unpack('<ififi', patched(ROW0, 20))
    lamps = patched(0x1346B8C, 9)
    assert (first, last) == (0, 0) and lamps[2] == lamps[8]
    assert patched(ROW0 + 20, 20 * 17) == read(ROW0 + 20, 20 * 17), 'other levels changed'
    got = (round(lod, 3), sun, round(cull, 3), lamps[2])
    assert got == EXPECT[name], got
    print('OK', name, len(writes), 'writes; LOD %s, sun views %+d, small-caster cull %s, lamp maps %d' % got)
