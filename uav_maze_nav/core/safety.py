import math

SELF_FILTER = 0.3


def valid_ranges(ranges, range_min: float, range_max: float):
    range_min = max(range_min, SELF_FILTER)
    for r in ranges:
        if math.isfinite(r) and range_min <= r <= range_max:
            yield r


def lidar_min(ranges, range_min: float, range_max: float):
    return min(valid_ranges(ranges, range_min, range_max), default=math.inf)


def sector_min(ranges, angle_min: float, angle_increment: float, center: float,
               half_width: float, range_min: float, range_max: float):
    best = math.inf
    range_min = max(range_min, SELF_FILTER)
    for i, r in enumerate(ranges):
        if not (math.isfinite(r) and range_min <= r <= range_max):
            continue
        a = angle_min + i * angle_increment
        diff = abs((a - center + math.pi) % (2 * math.pi) - math.pi)
        if diff <= half_width and r < best:
            best = r
    return best


def stale_sources(last_seen: dict, now: float, timeouts: dict):
    stale = []
    for name, limit in timeouts.items():
        t = last_seen.get(name)
        if t is None or now - t > limit:
            stale.append(name)
    return stale
