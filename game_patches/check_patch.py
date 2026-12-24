"""Self-check: python -I check_patch.py <eboot.bin> <patch.json>...  Read only, standard library."""
import json, struct, sys


def load(path):
    """Maps each PT_LOAD/RELRO through its SELF data segment, as Elf64::LoadSegment does."""
    d = open(path, 'rb').read()
    count = struct.unpack_from('<H', d, 0x18)[0]
    segs = [struct.unpack_from('<4Q', d, 0x20 + i * 32) for i in range(count)]
    elf = 0x20 + count * 32
    assert d[elf:elf + 4] == b'\x7fELF'
    phoff, phnum = struct.unpack_from('<Q', d, elf + 32)[0], struct.unpack_from('<H', d, elf + 56)[0]
    out = []
    for i in range(phnum):
        p_type, _, _, va, _, size = struct.unpack_from('<IIQQQQ', d, elf + phoff + i * 56)
        if p_type != 1:
            continue
        off = next(s[1] for s in segs if s[0] & 0x800 and (s[0] >> 20) & 0xFFF == i)
        out.append((va, d[off:off + size]))
    return out


def read(image, va, size):
    return next(b[va - base:va - base + size] for base, b in image if base <= va < base + len(b))


image = load(sys.argv[1])
for path in sys.argv[2:]:
    plan = json.load(open(path))
    assert (plan['id'], plan['version'], plan['process']) == ('PPSA26344', '01.512.000', 'eboot.bin')
    writes = [(int(e['offset'], 16), bytes.fromhex(e['off']), bytes.fromhex(e['on']), m)
              for m in plan['mods'] for e in m['memory']]
    for va, off, on, _ in writes:
        assert len(off) == len(on) and any(off) and off != on, hex(va)
        assert read(image, va, len(off)) == off, f'original bytes differ at {va:#x}'
    spans = sorted((va, va + len(off)) for va, off, _, _ in writes)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), 'overlap'
    va, anchor = writes[0][:2]
    assert sum(b.count(anchor) for _, b in image) == 1, 'anchor is not unique'
    # The locked index must select the size named in the file, and no size may exceed the output.
    table = bytearray(read(image, 0x1A785E0, 128))
    new = {wva: on for wva, _, on, _ in writes}
    table[:len(new.get(0x1A785E0, b''))] = new.get(0x1A785E0, b'')
    sizes = list(struct.iter_unpack('<II', table))
    code = new[0xD5E33C]
    assert code[0] == 0xB9 and code[5] == 0x90 and len(code) == 6
    locked = sizes[struct.unpack_from('<I', code, 1)[0]]
    out = struct.unpack('<II', new[0xD5C5D2][2:]) if 0xD5C5D2 in new else (3840, 2160)
    assert locked == ((1920, 1080) if '1080' in path else (2560, 1440)) and max(sizes) <= out, (locked, out)
    print('OK', path, len(writes), 'writes; render', locked, 'output', out)
