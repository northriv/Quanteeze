"""quanteeze.native_reads' C++ readers: a read of big segments shared with idle reader threads (QUANTEEZE_READ_HELP),
and reads past the file cache by O_DIRECT on Linux through each reader's bounce buffer (QUANTEEZE_READ_DIRECT) --
the same bytes as the file holds, at odd offsets and lengths, across the bounce buffer and to the file's odd end, a
failed segment among shared ones reported once."""
import sys
import time

import numpy as np
import pytest

from quanteeze import native_reads

pytestmark = pytest.mark.skipif(native_reads.libs() is None, reason='the C++ readers did not build')

MB = 1 << 20


def _file(path, size, seed=0):
    data = np.random.default_rng(seed).integers(0, 256, size, dtype=np.uint8)
    path.write_bytes(data.tobytes())
    return data


def _read(rd, path, spans, cache):
    dsts = [np.zeros(n, np.uint8) for _, n in spans]
    fut = rd.read([(path, o, n, d.ctypes.data) for (o, n), d in zip(spans, dsts)], cache=cache,
                  finish=lambda: [d.copy() for d in dsts])
    return fut.result(timeout=30.0)


def test_a_read_of_big_segments_is_shared_with_idle_readers(tmp_path, monkeypatch):
    monkeypatch.setenv('QUANTEEZE_READ_DIRECT', 'off')
    path = tmp_path / 'a.bin'
    data = _file(path, 12 * MB)
    spans = [(k * MB + 17 * k, MB - 3 * k) for k in range(10)]            # ten segments of about 1 MB
    rd = native_reads.Readers(workers=4)
    try:
        time.sleep(0.05)                                                   # the workers asleep: idle
        for _ in range(20):
            got = _read(rd, path, spans, cache=True)
            for (o, n), g in zip(spans, got):
                np.testing.assert_array_equal(g, data[o:o + n])
            if rd.counts()['helped']:
                break
            time.sleep(0.01)
        counts = rd.counts()
        assert counts['helped'] > 0 and counts['failed'] == 0
        assert counts['bytes_read'] >= sum(n for _, n in spans)
    finally:
        rd.close()


def test_help_off_reads_by_the_taker_alone(tmp_path, monkeypatch):
    monkeypatch.setenv('QUANTEEZE_READ_HELP', 'off')
    monkeypatch.setenv('QUANTEEZE_READ_DIRECT', 'off')
    path = tmp_path / 'a.bin'
    data = _file(path, 8 * MB)
    spans = [(k * MB, MB) for k in range(8)]
    rd = native_reads.Readers(workers=4)
    try:
        time.sleep(0.05)
        for _ in range(5):
            for (o, n), g in zip(spans, _read(rd, path, spans, cache=True)):
                np.testing.assert_array_equal(g, data[o:o + n])
        assert rd.counts()['helped'] == 0
    finally:
        rd.close()


def test_a_failed_segment_among_shared_ones_fails_the_read_once(tmp_path, monkeypatch):
    monkeypatch.setenv('QUANTEEZE_READ_DIRECT', 'off')
    path = tmp_path / 'a.bin'
    _file(path, 4 * MB)
    spans = [(0, MB), (MB, MB), (2 * MB, MB), (4 * MB - 100, MB)]          # the last past the file's end
    rd = native_reads.Readers(workers=4)
    try:
        time.sleep(0.05)
        with pytest.raises(OSError):
            _read(rd, path, spans, cache=True)
        counts = rd.counts()
        assert counts['failed'] == 1 and counts['completed'] == 0
        dst = np.zeros(10, np.uint8)                                       # the pool goes on serving
        rd.read([(path, 0, 10, dst.ctypes.data)], cache=True).result(timeout=5.0)
    finally:
        rd.close()


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='O_DIRECT reads are Linux\'s')
@pytest.mark.parametrize('setting', ['on', 'auto'])
def test_reads_past_the_cache_go_by_o_direct_with_the_same_bytes(tmp_path, monkeypatch, setting):
    monkeypatch.setenv('QUANTEEZE_READ_DIRECT', setting)
    if setting == 'auto':
        monkeypatch.setattr(native_reads, '_on_network', lambda path: False)
    path = tmp_path / 'a.bin'
    size = 13 * MB + 4321                                                  # an odd end
    data = _file(path, size, seed=1)
    spans = [(0, 4096), (1234, 777), (4095, 2), (MB - 1, 9 * MB + 3),     # aligned, odd, across a block, past BOUNCE
             (size - 5000, 5000), (size - 1, 1)]                           # to the odd end
    rd = native_reads.Readers(workers=3)
    try:
        for chunk in (spans[:3], spans[3:]):
            for (o, n), g in zip(chunk, _read(rd, path, chunk, cache=False)):
                np.testing.assert_array_equal(g, data[o:o + n])
        counts = rd.counts()
        assert counts['direct'] + counts['direct_off'] > 0                 # by O_DIRECT, or refused and read as before
        assert counts['direct'] == len(spans) or counts['direct_off'] == 1
        with pytest.raises(OSError):                                       # past the end by O_DIRECT too
            _read(rd, path, [(size - 10, 20)], cache=False)
    finally:
        rd.close()


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='O_DIRECT reads are Linux\'s')
def test_no_o_direct_where_off_on_a_network_filesystem_or_through_the_cache(tmp_path, monkeypatch):
    path = tmp_path / 'a.bin'
    data = _file(path, 2 * MB)
    for setting, network, cache in (('off', False, False), ('auto', True, False), ('on', False, True)):
        monkeypatch.setenv('QUANTEEZE_READ_DIRECT', setting)
        monkeypatch.setattr(native_reads, '_on_network', lambda p, network=network: network)
        rd = native_reads.Readers(workers=2)
        try:
            (got,) = _read(rd, path, [(100, MB)], cache=cache)
            np.testing.assert_array_equal(got, data[100:100 + MB])
            assert rd.counts()['direct'] == 0, (setting, network, cache)
        finally:
            rd.close()


def test_the_direct_setting_is_checked(monkeypatch):
    monkeypatch.setenv('QUANTEEZE_READ_DIRECT', 'sometimes')
    with pytest.raises(ValueError):
        native_reads.direct_setting()
