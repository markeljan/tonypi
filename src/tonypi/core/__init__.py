"""Tony's core: the shortest path between his senses, his body and his imagination (docs/CORE.md).

    paths    where the runtime files live
    bus      events between processes: publish(topic, data) / subscribe(prefix); no broker
    feed     shared memory: BodyFeed (every 100 Hz body sample) and Eye (camera frames)
    client   BodyClient: act / stop / look / context, and function definitions for a live voice model
"""
