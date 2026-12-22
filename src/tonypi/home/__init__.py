"""Tony's home devices, through Homebridge on the Pi: a live view of himself from the desk camera, and tools to find,
set up, read and control devices. See docs/HOME.md.

    homebridge.py  Homebridge's own REST API (accessories, plugins, config)
    hap.py rtp.py  open any Homebridge camera's live stream as a HomeKit controller (H.264 + sound over SRTP)
    eye.py         the desk eye: one shared live session, opened only while somebody watches
    daemon.py      tonypi-home: serves the desk eye on 127.0.0.1:8771, writes the "desk" eye, scores Tony's moves
    scan.py        what is on the network, and which Homebridge plugin fits it
    tools.py       the agent's tools: register(mcp)
"""
