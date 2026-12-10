from mobilerun.cli.devices.utils.connection import adb


def test_missing_adb_is_detected_from_path_not_error_message(monkeypatch):
    monkeypatch.setattr(adb.shutil, "which", lambda name: None)
    assert adb.adb_missing()
    monkeypatch.setattr(adb.shutil, "which", lambda name: "/bin/adb")
    assert not adb.adb_missing()
