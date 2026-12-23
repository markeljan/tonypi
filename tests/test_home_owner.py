"""The owner's Blink sign-in, against a Homebridge that says what the plugin's log says."""
import json
import os
import pty
import signal
import subprocess
import sys
import time
from pathlib import Path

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

    def __init__(self, says: list[list[str]], block: dict | None = None) -> None:
        self.says, self.block, self.copies, self.restarts = says, block or {}, {"100": {}}, 0
        self.in_ = block is not None

    def config(self, plugin):
        return [self.block]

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


def ctrl_c(ask):
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(5)


@pytest.fixture
def sign_in(monkeypatch, tmp_path, capsys):
    """run(what Homebridge says, *what is typed, block=the plugin's settings before)"""
    monkeypatch.setattr(settings, "CONFIG", tmp_path / "home.json")
    monkeypatch.setattr(cli, "check", lambda: print("checked"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    def run(says, *typed, block=None):
        hb, typed = FakeHomebridge(says, block), list(typed)

        def answer(ask):
            return x(ask) if callable(x := typed.pop(0)) else x

        monkeypatch.setattr(owner.Homebridge, "from_settings", lambda: hb)
        monkeypatch.setattr("builtins.input", answer)
        monkeypatch.setattr("getpass.getpass", answer)
        try:
            owner.blink()
            said = ""
        except SystemExit as e:
            said = str(e)
        assert not typed
        return hb, capsys.readouterr().out + said

    handlers = {s: signal.getsignal(s) for s in owner.ENDS}
    yield run
    for s, handler in handlers.items():
        signal.signal(s, handler)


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


def test_a_stopped_sign_in_takes_its_login_back(sign_in):
    hb, said = sign_in([CODE], "me@home.example", "s3cret", ctrl_c)
    assert "you stopped it" in said and hb.block == {} and hb.restarts == 1 and list(hb.copies) == ["100"]


def test_so_does_one_whose_window_was_closed(tmp_path):
    """On a real terminal, because closing one ends the input and sends a signal, one after the other."""
    program = f"""
import json, os, sys
from pathlib import Path
os.open(os.ttyname(0), os.O_RDWR)  # makes it the terminal of this session: closing it hangs up
sys.path.insert(0, {str(Path(__file__).parent)!r})
from test_home_owner import CODE, FakeHomebridge
from tonypi.home import owner, settings
settings.CONFIG, hb = Path({str(tmp_path)!r}, "home.json"), FakeHomebridge([CODE])
hb.restart = lambda: settings.CONFIG.with_name("after").write_text(json.dumps(hb.block))
owner.Homebridge.from_settings = lambda: hb
owner.blink()
"""
    terminal, inside = pty.openpty()
    window = subprocess.Popen([sys.executable, "-c", program], stdin=inside, stdout=inside, stderr=inside,
                              start_new_session=True)
    os.close(inside)
    for ask, answer in (("Blink email: ", "me@home.example"), ("(stays hidden): ", "s3cret"), ("Type it here: ", "")):
        said = ""
        while not said.endswith(ask):
            said += os.read(terminal, 4096).decode()
        if answer:
            os.write(terminal, f"{answer}\n".encode())
    os.close(terminal)
    window.wait(30)
    assert json.loads((tmp_path / "after").read_text()) == {}


def test_a_sign_in_that_works_survives_a_new_one_that_does_not(sign_in):
    login = {"username": "me@home.example", "password": "good"}
    hb, said = sign_in([REFUSED], "y", "me@home.example", "typo", block=login)
    assert hb.block == login and hb.restarts == 1 and "the sign-in from before is back" in said
    hb, _ = sign_in([], "y", ctrl_c, block=login)
    assert hb.block == login and hb.restarts == 0 and list(hb.copies) == ["100"]


def test_cameras_that_homebridge_only_remembers_are_no_sign_in(sign_in):
    hb, said = sign_in([IN], "me@home.example", "s3cret", "1", block={"enable-audio": True})
    assert "signed in already" not in said and hb.block["password"] == "s3cret"


def test_a_new_window_waits_until_the_older_one_has_tidied_up(tmp_path, monkeypatch, capsys):
    older = """
import sys, time
from pathlib import Path
from tonypi.home import owner, settings
settings.CONFIG = Path(sys.argv[1])
with owner._newest_window():
    owner._when_ended(owner._stop)
    try:
        print("open", flush=True)
        for _ in range(200):  # short naps: a signal just before a long one would only be noticed after it
            time.sleep(0.05)
    except KeyboardInterrupt:
        time.sleep(0.5)
        settings.CONFIG.with_name("tidy").touch()
"""
    monkeypatch.setattr(settings, "CONFIG", tmp_path / "home.json")
    p = subprocess.Popen([sys.executable, "-c", older, str(settings.CONFIG)], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline() == "open\n"
    with owner._newest_window():
        assert Path(tmp_path / "tidy").exists() and "Another sign-in window" in capsys.readouterr().out
    assert p.wait(5) == 0


def test_only_a_person_at_a_terminal_can_sign_in(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    for ask in (owner.blink, owner.page):
        with pytest.raises(SystemExit, match="the owner runs this in a terminal"):
            ask()
