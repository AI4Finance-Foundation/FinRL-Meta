import importlib.util
import re
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MONITOR_DIR = (
    REPO_ROOT / "meta" / "env_future_trading" / "wt4elegantrl" / "wtpy" / "monitor"
)
WTPY_DIR = REPO_ROOT / "meta" / "env_future_trading" / "wt4elegantrl" / "wtpy"


class _StubFlask:
    def __init__(self, import_name, **kwargs):
        self.import_name = import_name
        self.kwargs = kwargs
        self.secret_key = None
        self.routes = []

    def route(self, rule, **options):
        def decorator(func):
            self.routes.append((rule, func))
            return func

        return decorator

    def run(self, port=None, host=None):
        self.run_args = (port, host)


class _StubDataMgr:
    def __init__(self, *args, **kwargs):
        pass

    def get_db(self):
        return None


class _StubWatchDog:
    def __init__(self, *args, **kwargs):
        pass


class _StubPushServer:
    def __init__(self, *args, **kwargs):
        pass


class _StubWtLogger:
    def __init__(self, *args, **kwargs):
        pass


class _StubWatcherSink:
    pass


def _make_pkg(name, path):
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    return mod


def _load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def wtpy_modules(monkeypatch):
    wtpy_stub = _make_pkg("wtpy", [])
    wtpy_stub.WtDtServo = object
    stubs = {
        "chardet": types.ModuleType("chardet"),
        "flask": types.SimpleNamespace(
            Flask=_StubFlask,
            make_response=lambda x: x,
            redirect=lambda x: x,
            request=types.SimpleNamespace(),
            session={},
        ),
        "flask_compress": types.SimpleNamespace(Compress=lambda app: None),
        "wtpy": wtpy_stub,
        "wtpy.WtCoreDefs": types.SimpleNamespace(
            BarList=object,
            TickList=object,
            WTSBarStruct=object,
            WTSTickStruct=object,
        ),
        "wtpy.WtUtilDefs": types.SimpleNamespace(singleton=lambda cls: cls),
        "wtpy.wrapper": types.ModuleType("wtpy.wrapper"),
        "wtpy.wrapper.WtDtServoApi": types.SimpleNamespace(WtDtServoApi=lambda: None),
        "meta": _make_pkg("meta", REPO_ROOT / "meta"),
        "meta.env_future_trading": _make_pkg(
            "meta.env_future_trading",
            REPO_ROOT / "meta" / "env_future_trading",
        ),
        "meta.env_future_trading.wt4elegantrl": _make_pkg(
            "meta.env_future_trading.wt4elegantrl",
            REPO_ROOT / "meta" / "env_future_trading" / "wt4elegantrl",
        ),
        "_test_wtpy_pkg": _make_pkg("_test_wtpy_pkg", WTPY_DIR),
        "_test_wtpy_pkg.monitor": _make_pkg("_test_wtpy_pkg.monitor", MONITOR_DIR),
        "_test_wtpy_pkg.monitor.DataMgr": types.SimpleNamespace(
            backup_file=lambda *a, **kw: None,
            DataMgr=_StubDataMgr,
        ),
        "_test_wtpy_pkg.monitor.EventReceiver": types.SimpleNamespace(
            EventReceiver=object,
            EventSink=object,
        ),
        "_test_wtpy_pkg.monitor.PushSvr": types.SimpleNamespace(
            PushServer=_StubPushServer,
        ),
        "_test_wtpy_pkg.monitor.WatchDog": types.SimpleNamespace(
            WatchDog=_StubWatchDog,
            WatcherSink=_StubWatcherSink,
        ),
        "_test_wtpy_pkg.monitor.WtBtMon": types.SimpleNamespace(WtBtMon=object),
        "_test_wtpy_pkg.monitor.WtLogger": types.SimpleNamespace(
            WtLogger=_StubWtLogger,
        ),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delenv("WTPY_SECRET_KEY", raising=False)

    wt_mon_svr = _load_module_from_path(
        "_test_wtpy_pkg.monitor.WtMonSvr", MONITOR_DIR / "WtMonSvr.py"
    )
    wt_dt_servo = _load_module_from_path(
        "_test_wtpy_pkg.WtDtServo", WTPY_DIR / "WtDtServo.py"
    )
    return wt_mon_svr, wt_dt_servo


def test_wtmonsvr_generates_unique_random_secret_keys(wtpy_modules):
    wt_mon_svr, _ = wtpy_modules
    WtMonSvr = wt_mon_svr.WtMonSvr
    srv1 = WtMonSvr(deploy_dir=".")
    srv2 = WtMonSvr(deploy_dir=".")

    assert re.fullmatch(r"[0-9a-f]{64}", srv1.app.secret_key)
    assert re.fullmatch(r"[0-9a-f]{64}", srv2.app.secret_key)
    assert srv1.app.secret_key != srv2.app.secret_key


def test_wtmonsvr_uses_env_secret_key(wtpy_modules, monkeypatch):
    wt_mon_svr, _ = wtpy_modules
    monkeypatch.setenv("WTPY_SECRET_KEY", "env-provided-secret-key")
    srv = wt_mon_svr.WtMonSvr(deploy_dir=".")
    assert srv.app.secret_key == "env-provided-secret-key"


def test_wtmonsvr_prefers_explicit_secret_key_over_env(wtpy_modules, monkeypatch):
    wt_mon_svr, _ = wtpy_modules
    monkeypatch.setenv("WTPY_SECRET_KEY", "env-provided-secret-key")
    srv = wt_mon_svr.WtMonSvr(deploy_dir=".", secret_key="explicit-deployment-secret")
    assert srv.app.secret_key == "explicit-deployment-secret"


@pytest.mark.parametrize("bad_key", ["", "   "])
def test_wtmonsvr_rejects_blank_explicit_secret_key(wtpy_modules, bad_key):
    wt_mon_svr, _ = wtpy_modules
    with pytest.raises(ValueError):
        wt_mon_svr.WtMonSvr(deploy_dir=".", secret_key=bad_key)


def test_wtdtservo_generates_random_and_configurable_secret_keys(
    wtpy_modules, monkeypatch
):
    _, wt_dt_servo = wtpy_modules
    WtDtServo = wt_dt_servo.WtDtServo

    servo1 = WtDtServo()
    monkeypatch.setattr(servo1, "commitConfig", lambda: None)
    servo1.runServer(bSync=False)
    if getattr(servo1, "worker", None) is not None:
        servo1.worker.join(timeout=2)

    key1 = servo1.server_inst.secret_key
    assert re.fullmatch(r"[0-9a-f]{64}", key1)

    servo2 = WtDtServo()
    monkeypatch.setattr(servo2, "commitConfig", lambda: None)
    servo2.runServer(bSync=False)
    if getattr(servo2, "worker", None) is not None:
        servo2.worker.join(timeout=2)

    key2 = servo2.server_inst.secret_key
    assert re.fullmatch(r"[0-9a-f]{64}", key2)
    assert key1 != key2

    monkeypatch.setenv("WTPY_SECRET_KEY", "servo-env-secret")
    servo3 = WtDtServo()
    monkeypatch.setattr(servo3, "commitConfig", lambda: None)
    servo3.runServer(bSync=False)
    if getattr(servo3, "worker", None) is not None:
        servo3.worker.join(timeout=2)
    assert servo3.server_inst.secret_key == "servo-env-secret"

    servo4 = WtDtServo()
    monkeypatch.setattr(servo4, "commitConfig", lambda: None)
    servo4.runServer(bSync=False, secret_key="servo-explicit-secret")
    if getattr(servo4, "worker", None) is not None:
        servo4.worker.join(timeout=2)
    assert servo4.server_inst.secret_key == "servo-explicit-secret"

    servo5 = WtDtServo()
    with pytest.raises(ValueError):
        servo5.runServer(bSync=False, secret_key="   ")
