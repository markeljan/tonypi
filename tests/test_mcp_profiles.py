"""The tool registration boundary is process scoped, with no everyday tool to enable learning."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from tonypi import mcp_server as server


def profile_tools(profile):
    code = 'import asyncio,json; from tonypi.mcp_server import mcp; print(json.dumps([x.name for x in asyncio.run(mcp.list_tools())]))'
    p = subprocess.run([sys.executable, '-c', code], env={**os.environ, 'TONYPI_MCP_PROFILE': profile},
                       capture_output=True, text=True, check=True)
    return set(json.loads(p.stdout))


def test_everyday_has_only_the_curated_lab_home_and_memory_tools_and_learning_is_separate():
    everyday = profile_tools('everyday')
    assert everyday == server.EVERYDAY_TOOLS | server.HOME_TOOLS | server.MIND_TOOLS and len(everyday) == 29
    assert server.MIND_TOOLS == {'recall', 'remember', 'forget'}
    assert {'lab_moves', 'lab_try', 'lab_save', 'lab_run', 'lab_dream', 'lab_practise'} <= everyday  # sim-gated self-made moves
    assert not {'set_pose', 'play_frames', 'set_torque'} & everyday
    learning = profile_tools('learning')
    assert everyday < learning
    assert {'set_pose', 'play_frames', 'set_torque', 'get_joints', 'calibration', 'servo_calibrate',
            'body_sweep', 'trial', 'compare', 'simulate_motion'} <= learning


def test_a_session_without_a_body_gets_no_tool_that_moves_it():
    from tonypi.voice.live import BODY_TOOLS

    assert server.EVERYDAY_TOOLS - set(BODY_TOOLS) == {'perceive', 'stop', 'status', 'lab_moves', 'lab_dream'}


def test_he_updates_himself_when_he_stands_still(monkeypatch):
    call = lambda: json.loads(asyncio.run(server.mcp.call_tool('update_myself', {})).content[0].text)  # noqa: E731
    now = {'busy': False, 'torque_on': 0}
    monkeypatch.setattr(server.tonyd, 'state', lambda fresh: now)
    monkeypatch.setattr(server.version, 'update', lambda: ['He walks straight'])
    assert call() == {'begins_in_s': server.version.IN_S, 'new': ['He walks straight'], 'how_many': 1}
    monkeypatch.setattr(server.version, 'update', lambda: [])
    assert call() == {'begins_in_s': None, 'new': [], 'how_many': 0}
    now['torque_on'] = 16
    with pytest.raises(ToolError, match='moving'):
        server.update_myself()


def test_the_whole_room_in_one_picture_for_his_mind_and_when_asked_for_his_human(monkeypatch):
    kept = []
    monkeypatch.setattr(server.body, 'look_around', lambda: {'jpeg': b'wide', 'shows': 'the room', 'why': None})
    monkeypatch.setattr(server.pictures, 'keep', lambda *picture: kept.append(picture))
    says, image = server.look_around()
    assert image.data == b'wide' and json.loads(says) == {'shows': 'the room', 'why_not_more': None} and not kept
    server.look_around(keep=True)
    assert kept == [(b'wide', 'head', 'I looked around: the room')]


def test_his_mind_turns_him_and_sends_him_to_somebody_or_back(monkeypatch):
    asked = []
    for name in ('turn', 'face', 'come', 'go_back'):
        monkeypatch.setattr(server.body, name, lambda *a, name=name: asked.append((name, *a)) or {'why': None})
    call = lambda tool, **args: asyncio.run(server.mcp.call_tool(tool, args))  # noqa: E731
    call('turn', to='left')
    call('turn', to='right', degrees=30)
    call('turn', to='somebody')
    call('go', to='somebody')
    call('go', to='my_place')
    assert asked == [('turn', 90), ('turn', -30), ('face',), ('come',), ('go_back',)]
    for wrong in ({'to': 'up'}, {'to': 'left', 'degrees': 5}, {'to': 'left', 'degrees': 720}):
        with pytest.raises(Exception, match='validation error'):
            call('turn', **wrong)
    assert len(asked) == 5


def test_on_the_robot_the_learning_tools_have_a_server_that_runs_only_when_asked():
    units = Path(server.__file__).parents[2] / 'provision/systemd'
    everyday, learning = ((units / f'tonypi-mcp{x}.service').read_text() for x in ('', '-learning'))
    assert 'UnsetEnvironment=TONYPI_MCP_PROFILE' in everyday and 'TONYPI_MCP_PORT=8765' in everyday  # gemini.env had it
    assert 'TONYPI_MCP_PROFILE=learning' in learning and 'TONYPI_MCP_HOST=127.0.0.1 TONYPI_MCP_PORT=8768' in learning
    assert '\n[Install]' not in learning  # it cannot be enabled at boot


def test_hidden_tool_cannot_be_called_through_everyday_mcp():
    with pytest.raises(Exception, match='Unknown tool|unknown tool'):
        asyncio.run(server.mcp.call_tool('set_pose', {'positions': {'1': 500}}))


@pytest.mark.parametrize('call', [lambda: server.move('jump'), lambda: server.move('forward', 0),
    lambda: server.move('forward', True), lambda: server.posture('somersault'), lambda: server.gesture('random'),
    lambda: server.look(float('nan'), 0), lambda: server.look(61, 0), lambda: server.perceive('upload'),
    lambda: server.say(''), lambda: server.run_skill('wave', wait='false')])
def test_validation_refuses_before_any_daemon_call(monkeypatch, call):
    class NoRobot:
        def call(self, *args, **kwargs):
            pytest.fail('invalid argument reached the robot')
    monkeypatch.setattr(server, 'tonyd', NoRobot())
    with pytest.raises(ToolError):
        call()


def test_everyday_routes_to_curated_daemon_not_raw_run(monkeypatch):
    calls = []
    class Robot:
        def call(self, op, **kwargs):
            calls.append((op, kwargs))
            return {'job': {'state': 'queued'}}
    monkeypatch.setattr(server, 'tonyd', Robot())
    server.move('backward', 2, False)
    server.run_skill('wave')
    assert [c[0] for c in calls] == ['execute', 'execute']
    assert calls[0][1]['skill'] == 'walk_backward' and calls[0][1]['count'] == 2
