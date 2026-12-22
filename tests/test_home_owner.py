"""The owner's Blink sign-in, against a Homebridge that says what the plugin's log says."""
import json
import time

import pytest

from tonypi.home import cli, owner, settings
from tonypi.home.hap import Camera

CODE = ["Blink: 2FA verification required. Enter your verification code in the plugin config ...",
        "Error: 2FA verification required. Enter your PIN code ..."]
WRONG_CODE = ["Blink: Running full auth + 2FA flow...", "Error: 2FA verification failed: invalid PIN.",
              "Blink 2FA failed. Enter a fresh PIN in the config and restart."]
IN = ["Blink: Authentication + 2FA verification successful", "Blink discovered: 1 networks, 2 cameras, 0 doorbells"]
REFUSED = ["Error: Blink OAuth sign-in failed with status 401. Unrecognized signin response",
           "Blink initialization failed. Retrying in 30 seconds..."]
LOCKED = ["Error: Blink OAuth sign-in failed with status 429.", "Blink is limiting sign-ins for this account."]


class FakeHomebridge:
    """Each restart answers with the next of `says`."""

    def __init__(self, says: list[list[str]]) -> None:
        self.says, self.block, self.copies, self.restarts = says, {}, {"100": {}}, 0
        self.in_ = False

    def cameras(self):
        return [Camera(n, "127.0.0.1", 1, 1, maker="Blink") for n in ("Porch", "Desk") if self.in_]

    def owner_settings(self, plugin, values):
        assert plugin == owner.BLINK
        self.copies[str(int(time.time() * 1000) + len(self.copies))] = dict(self.block)
        self.block = {k: v for k, v in {**self.block, **values}.items() if v is not None}

    def log(self, seconds, restart, until):
        lines = self.says.pop(0)
        self.in_ = lines is IN
        return iter(lines)

    def restart(self):
        self.restarts += 1

    def call(self, method, path):
        if method == "GET":
            return [{"id": i} for i in self.copies]
        del self.copies[path.rsplit("/", 1)[1]]


@pytest.fixture
def sign_in(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(settings, "CONFIG", tmp_path / "home.json")
    monkeypatch.setattr(cli, "check", lambda: print("checked"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    def run(says, *typed):
        hb, typed = FakeHomebridge(says), list(typed)
        monkeypatch.setattr(owner.Homebridge, "from_settings", lambda: hb)
        monkeypatch.setattr("builtins.input", lambda ask: typed.pop(0))
        monkeypatch.setattr("getpass.getpass", lambda ask: typed.pop(0))
        try:
            owner.blink()
            said = ""
        except SystemExit as e:
            said = str(e)
        return hb, capsys.readouterr().out + said

    return run


def test_signing_in_keeps_the_password_and_nothing_else(sign_in):
    hb, said = sign_in([CODE, WRONG_CODE, IN], "me@home.example", "s3cret", "111111", "222222", "2")
    assert hb.block == {"username": "me@home.example", "password": "s3cret"}  # the code is used up
    assert list(hb.copies) == ["100"] and hb.restarts == 0  # an older copy of the settings is not ours to delete
    assert json.loads(settings.CONFIG.read_text()) == {"desk_camera": "Desk"}
    assert settings.CONFIG.stat().st_mode & 0o777 == 0o600
    assert "Signed in. Blink has 1 networks" in said and said.endswith("checked\n")
    assert not any(x in said for x in ("s3cret", "111111", "222222"))


@pytest.mark.parametrize(("says", "typed", "why"), [
    ([REFUSED], [], "refused the email or the password"),
    ([LOCKED], [], "Wait an hour"),
    ([[]], [], "said nothing"),
    ([CODE, WRONG_CODE, WRONG_CODE], ["1", "2"], "did not take the code"),
    ([CODE], [""], "Not signed in")])
def test_a_failed_sign_in_is_not_tried_again_and_leaves_nothing(sign_in, says, typed, why):
    hb, said = sign_in(says, "me@home.example", "s3cret", *typed)
    assert why in said and "s3cret" not in said
    assert hb.block == {} and list(hb.copies) == ["100"]
    assert hb.restarts == 1  # so that the plugin forgets them too and stops trying


def test_only_a_person_at_a_terminal_can_sign_in(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    for ask in (owner.blink, owner.page):
        with pytest.raises(SystemExit, match="the owner runs this in a terminal"):
            ask()
