# The Python scanner's document stream, used by LiveShotWatcher as a shot clock.
#
# Scans run by the Python scanner (GeecsScanner + GeecsBluesky's queueserver
# worker) send no per-shot multicast: the worker pushes each shot's Path>> to
# the devices over their TCP connections only, and writes no .tdms. What it
# does publish is the bluesky document stream, through bluesky-0MQ-proxy's out
# port (the worker's [qserver] doc_addr, by default <worker host>:5568). Each
# message is
#     b'<prefix> <name> <pickled document>'      (prefix empty by default)
# and the documents used here are:
#   start       scan_number, scan_folder (the claimed .../scans/ScanNNN folder,
#               as the worker host sees it), geecs_scalar_headers (event key ->
#               'Device Variable', the s-file's column) and
#               geecs_column_aliases ('Device Variable' -> alias)
#   descriptor  the stream name of each descriptor uid ('primary' = one row per shot)
#   event /     a primary row: announced_shot (scan mode: the number in the
#   event_page  shot's file names, ScanNNN_<device>_SSS.<ext>), bin_number,
#               the motors, and per required stamped device
#               <device>-answered: the acq_timestamp of the record that
#               answered the shot
#   <device>_stream events: a device's per-shot records (its scalars and
#               <device>-acq_timestamp); a shot-table run's devices record
#               here, not in the primary row
#   stop        exit_status ('success', 'abort', 'fail')
#
# DocStreamListener receives them in a thread and queues TriggerEvents, the
# same kind as live_trigger.TriggerListener's: 'start' (top, scan, plus
# ``headers`` and ``column_aliases``), 'shot' (top, scan, shot, plus the row
# as ``event.row``), 'record' (top, scan, plus ``device`` and ``row``) and
# 'end' (top, scan, ``exit_status``). A primary row arrives once the shot's
# devices have delivered, so its files are normally already written.
#
# The documents are pickled: they are unpickled with a restricted unpickler
# that only builds numpy / datetime / container objects, and a document that
# needs anything else is skipped (counted in ``skipped``). Use it on the lab
# network only.

import io
import os
import pickle
import queue
import re
import threading
import time

from PyGEECSPlotter.scan_data_analyzers.live_trigger import TriggerEvent

#: A device's own stream: ``<device>_stream`` (geecs_data_utils.shot_join).
DEVICE_STREAM_SUFFIX = '_stream'
#: A primary row's ``<device>-answered``: the stamp of the record that answered it.
ANSWERED_SUFFIX = '-answered'
#: A record's stamp, ``<device>-acq_timestamp``.
STAMP_SUFFIX = '-acq_timestamp'

_SCAN_FOLDER = re.compile(r'^(?P<top>.+)[\\/]scans[\\/]Scan(?P<scan>\d{3,})[\\/]?$')

# (module, name) the documents may need; everything else is refused.
_ALLOWED = {
    ('collections', 'OrderedDict'),
    ('datetime', 'datetime'), ('datetime', 'date'), ('datetime', 'time'),
    ('datetime', 'timedelta'), ('datetime', 'timezone'),
    ('builtins', 'complex'), ('builtins', 'set'), ('builtins', 'frozenset'),
    ('builtins', 'slice'), ('builtins', 'bytearray'),
}
_NUMPY_ALLOWED = {'scalar', '_reconstruct', 'ndarray', 'dtype', '_frombuffer'}


class _DocUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        if module.split('.')[0] == 'numpy' and name in _NUMPY_ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'refusing {module}.{name}')


def load_document(payload):
    """A pickled bluesky document, unpickled with the restricted unpickler."""
    return _DocUnpickler(io.BytesIO(payload)).load()


def parse_message(message, prefix=b''):
    """``(name, document)`` of one proxy message, or None if it isn't for ``prefix``.
    Raises ``ValueError`` / ``pickle.UnpicklingError`` for a malformed one."""
    head, name, payload = message.split(b' ', 2)
    if head != prefix:
        return None
    return name.decode(), load_document(payload)


def parse_address(address):
    """``'host:5568'`` or ``'tcp://host:5568'`` -> ``'tcp://host:5568'``."""
    address = address.strip()
    return address if '://' in address else f'tcp://{address}'


def _rows(doc, page):
    """The rows of an event (one) or an event page (columns of lists)."""
    data = doc.get('data') or {}
    if not page:
        return [data]
    columns = list(data)
    return [dict(zip(columns, values)) for values in zip(*(data[c] for c in columns))]


def _as_int(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number == number else None      # NaN -> None


class DocStreamListener:
    r"""
    Receive the Python scanner's document stream in a thread.

    Parameters
    ----------
    address : str
        The 0MQ proxy's out port, e.g. ``'192.168.14.39:5568'`` (the worker's
        ``[qserver] doc_addr``).
    accept : callable
        ``accept(top)``: True for a day folder (local path) of the watched
        experiment. Other runs are ignored.
    root_map : (str, str), optional
        ``(remote_root, local_root)``: the data root as the worker host sees
        it and its local mapping, e.g. ``('/mnt/pdna2/data', r'N:\data')``.
        None: the start document's paths are used as they are.
    wake : threading.Event, optional
        Set whenever an event is queued.
    prefix : bytes
        The publisher's prefix (empty for the GEECS worker).
    stream : str
        The stream whose events are shots.

    ``drain()`` returns the queued events. A run is followed from its start
    document; one that started before the listener did is not seen (its
    shots are found by folder polling).
    """

    def __init__(self, address, accept, root_map=None, wake=None, prefix=b'', stream='primary'):
        self.address = parse_address(address)
        self.accept = accept
        self.root_map = root_map
        self.wake = wake
        self.prefix = bytes(prefix)
        self.stream = stream
        self.events = queue.Queue()
        self.packets = 0                 # every message received
        self.skipped = 0                 # messages that could not be read
        self.rejected = 0                # runs for another folder (or no scan folder)
        self.last_rejected = None        # the latest of those
        self.no_shot = 0                 # primary rows without announced_shot (not scan mode)
        self.last_packet = None          # monotonic time of the last message
        self.error = None
        self.run = None                  # (uid, top, scan) of the run being followed
        self._descriptors = {}           # descriptor uid -> stream name, for that run
        self._stop = threading.Event()
        self._thread = None
        self._ready = threading.Event()

    @property
    def group(self):                     # for the watcher's log line, as TriggerListener
        return self.address

    @property
    def port(self):
        return self.address.rsplit(':', 1)[-1]

    def start(self):
        import zmq                       # pyzmq: the 'live' extra
        self._zmq = zmq
        self._thread = threading.Thread(target=self._run, daemon=True, name='geecs-docstream')
        self._thread.start()
        self._ready.wait(5.0)
        if self.error is not None:
            raise OSError(f'cannot subscribe to {self.address}: {self.error!r}')
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)

    def alive(self):
        return self._thread is not None and self._thread.is_alive()

    def drain(self):
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    # ------------------------------------------------------------------
    def to_local(self, path):
        """The worker's path moved from the remote root to the local one."""
        if self.root_map:
            remote, local = (r.rstrip('\\/') for r in self.root_map)
            norm = lambda p: p.replace('\\', '/').lower()
            if norm(path).startswith(norm(remote)) and path[len(remote):][:1] in ('\\', '/'):
                rest = path[len(remote):].replace('\\', '/').strip('/').split('/')
                return os.path.join(local, *rest)
        return path

    def _put(self, event):
        self.events.put(event)
        if self.wake is not None:
            self.wake.set()

    def handle(self, name, doc, t=None):
        """Apply one document (also used by tests); queues the events it makes."""
        t = time.monotonic() if t is None else t
        if name == 'start':
            self._start(doc, t)
        elif self.run is None:
            return
        elif name == 'descriptor':
            if doc.get('run_start') == self.run[0]:
                self._descriptors[doc.get('uid')] = doc.get('name')
        elif name in ('event', 'event_page'):
            stream = self._descriptors.get(doc.get('descriptor'))
            if stream == self.stream:
                self._shots(doc, name == 'event_page', t)
            elif stream and stream.endswith(DEVICE_STREAM_SUFFIX):
                self._records(stream[:-len(DEVICE_STREAM_SUFFIX)], doc, name == 'event_page', t)
        elif name == 'stop':
            if doc.get('run_start') == self.run[0]:
                uid, top, scan = self.run
                ev = TriggerEvent('end', t, self.address, f'stop {doc.get("exit_status")}', top, scan)
                ev.exit_status = doc.get('exit_status')
                self._put(ev)
                self.run = None
                self._descriptors = {}

    def _start(self, doc, t):
        self.run = None
        self._descriptors = {}
        folder = doc.get('scan_folder')
        m = _SCAN_FOLDER.match(self.to_local(str(folder))) if folder else None
        if not m:
            self.rejected += 1
            self.last_rejected = folder
            return
        top = m.group('top')
        if not self.accept(top):
            self.rejected += 1
            self.last_rejected = top
            return
        scan = _as_int(doc.get('scan_number'))
        if scan is None:
            scan = int(m.group('scan'))
        self.run = (doc.get('uid'), top, scan)
        ev = TriggerEvent('start', t, self.address, f'start Scan{scan:03d}', top, scan)
        ev.plan_name = doc.get('plan_name')
        ev.headers = dict(doc.get('geecs_scalar_headers') or {})
        ev.column_aliases = dict(doc.get('geecs_column_aliases') or {})
        self._put(ev)

    def _records(self, device, doc, page, t):
        uid, top, scan = self.run
        for row in _rows(doc, page):
            ev = TriggerEvent('record', t, self.address, f'Scan{scan:03d} {device} record', top, scan)
            ev.device, ev.row = device, row
            self._put(ev)

    def _shots(self, doc, page, t):
        uid, top, scan = self.run
        for row in _rows(doc, page):
            shot = _as_int(row.get('announced_shot'))
            if shot is None:
                self.no_shot += 1
                continue
            ev = TriggerEvent('shot', t, self.address, f'Scan{scan:03d} shot {shot}', top, scan, shot)
            ev.row = row
            self._put(ev)

    def _run(self):
        zmq = self._zmq
        try:
            context = zmq.Context.instance()
            sock = context.socket(zmq.SUB)
            sock.setsockopt(zmq.SUBSCRIBE, b'')
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(self.address)
        except Exception as err:          # bad address
            self.error = err
            self._ready.set()
            return
        self._ready.set()
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        try:
            while not self._stop.is_set():
                if not poller.poll(500):  # ms, so stop() is noticed
                    continue
                message = sock.recv()
                t = time.monotonic()
                self.packets += 1
                self.last_packet = t
                try:
                    parsed = parse_message(message, self.prefix)
                except Exception:
                    self.skipped += 1
                    continue
                if parsed is not None:
                    try:
                        self.handle(*parsed, t=t)
                    except Exception:
                        self.skipped += 1
        except Exception as err:
            if not self._stop.is_set():
                self.error = err
        finally:
            sock.close(0)
