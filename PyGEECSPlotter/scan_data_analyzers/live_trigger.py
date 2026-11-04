# GEECS master-control multicast, used by LiveShotWatcher as a shot clock.
#
# Each experiment's master control multicasts, on its own group:
#   ScanStart>>ControlRoom>>CAM-CR-Beampointing1 exposure>><host>
#   Path>>\\<host>\<share>\data\ControlRoom\Y2026\11-Nov\26_1104\scans\Scan002\xxx\Scan002_xxx_001.fileextension
#   ScanEnd>>ControlRoom>>CAM-CR-Beampointing1 exposure>><host>
# plus 'Empty' heartbeats from other senders. 'Path>>' is a template (xxx and
# .fileextension are placeholders): it names the day folder, scan and shot,
# about 0.3-2 s before that shot's files and .tdms row exist. ScanEnd carries
# no scan number: it ends the scan its sender last named.
#
# TriggerListener receives them in a thread, keeps those for the watched
# experiment, and queues them as TriggerEvents for the watcher's loop.

import os
import queue
import re
import socket
import struct
import threading
import time

_SHOT = re.compile(r'^(?P<top>.+)[\\/]scans[\\/]Scan(?P<scan>\d{3,})[\\/][^\\/]+[\\/]'
                   r'Scan\d{3,}_.+_(?P<shot>\d+)\.[^.\\/]+$')


class TriggerEvent:
    """One master-control message: ``kind`` is 'start', 'shot' or 'end'; for a
    shot, ``top`` (local day folder), ``scan`` and ``shot``."""

    def __init__(self, kind, t, sender, text, top=None, scan=None, shot=None):
        self.kind, self.t, self.sender, self.text = kind, t, sender, text
        self.top, self.scan, self.shot = top, scan, shot

    def __repr__(self):
        return (f'TriggerEvent({self.kind}, scan={self.scan}, shot={self.shot}, from {self.sender})'
                if self.kind == 'shot' else f'TriggerEvent({self.kind}, from {self.sender})')


def unc_of_drive(path):
    """``(drive, '\\\\server\\share')`` for a path on a mapped network drive
    (Windows), else None."""
    drive = os.path.splitdrive(os.fspath(path))[0]
    if len(drive) != 2 or drive[1] != ':' or os.name != 'nt':
        return None
    import ctypes
    from ctypes import wintypes
    buf = ctypes.create_unicode_buffer(1024)
    size = wintypes.DWORD(len(buf))
    try:
        rc = ctypes.WinDLL('mpr').WNetGetConnectionW(drive, buf, ctypes.byref(size))
    except (OSError, AttributeError):
        return None
    return (drive, buf.value) if rc == 0 and buf.value else None


def parse_group(trigger):
    """``'<multicast-group>:58456'`` or ``('<multicast-group>', 58456)`` -> ``(group, port)``."""
    if isinstance(trigger, str):
        group, port = trigger.rsplit(':', 1)
        return group, int(port)
    group, port = trigger
    return group, int(port)


class TriggerListener:
    """
    Receive master-control messages on ``group:port`` in a thread.

    Parameters
    ----------
    trigger : str or (str, int)
        The experiment's group, e.g. ``'<multicast-group>:58456'``.
    accept : callable
        ``accept(top)``: True for a day folder (local path) of the watched
        experiment. Other experiments' messages are ignored.
    share_map : dict, optional
        ``{'\\\\server\\share': 'N:'}``, to turn the UNC paths in the messages
        into local ones. ``'\\\\*\\share'`` matches that share on any host
        (the same server is often reached under several addresses).
    wake : threading.Event, optional
        Set whenever an event is queued.

    ``drain()`` returns the queued events. ScanStart / ScanEnd (which carry no
    path) are kept only from senders whose Path messages were accepted.
    """

    def __init__(self, trigger, accept, share_map=None, wake=None):
        self.group, self.port = parse_group(trigger)
        self.accept = accept
        self.share_map = sorted((share_map or {}).items(), key=lambda kv: -len(kv[0]))
        self.wake = wake
        self.events = queue.Queue()
        self.packets = 0                 # every packet received
        self.malformed = 0               # Path messages not understood
        self.last_packet = None          # monotonic time of the last packet
        self.senders = set()             # senders of accepted Path messages
        self.error = None
        self._stop = threading.Event()
        self._sock = None
        self._thread = None

    def start(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('', self.port))
        mreq = struct.pack('4sl', socket.inet_aton(self.group), socket.INADDR_ANY)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        sock.settimeout(0.5)            # so stop() is noticed
        self._sock = sock
        self._thread = threading.Thread(target=self._run, daemon=True, name='geecs-trigger')
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass

    def alive(self):
        return self._thread is not None and self._thread.is_alive()

    def drain(self):
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    def to_local(self, path):
        for unc, local in self.share_map:
            if unc.startswith('\\\\*\\'):           # any host: '\\*\share'
                m = re.match(r'\\\\[^\\]+\\' + re.escape(unc[4:]) + r'(?=\\|$)', path, re.I)
                if m:
                    return local + path[m.end():]
            elif path.lower().startswith(unc.lower()):
                return local + path[len(unc):]
        return path

    def parse(self, text, sender, t):
        """The TriggerEvent for one message, or None (ignored)."""
        text = text.strip().strip('\x00').strip()
        if text.startswith('Path>>'):
            m = _SHOT.match(self.to_local(text[len('Path>>'):].strip()))
            if not m:
                self.malformed += 1
                return None
            if not self.accept(m.group('top')):
                return None
            self.senders.add(sender)
            return TriggerEvent('shot', t, sender, text, m.group('top'), int(m.group('scan')),
                                int(m.group('shot')))
        for prefix, kind in (('ScanStart', 'start'), ('ScanEnd', 'end')):
            if text.startswith(prefix) and sender in self.senders:
                return TriggerEvent(kind, t, sender, text)
        return None

    def _run(self):
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError as err:
                if not self._stop.is_set():
                    self.error = err
                return
            t = time.monotonic()
            self.packets += 1
            self.last_packet = t
            event = self.parse(data.decode('utf-8', errors='replace'), addr[0], t)
            if event is not None:
                self.events.put(event)
                if self.wake is not None:
                    self.wake.set()
