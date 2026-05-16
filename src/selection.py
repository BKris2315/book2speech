from __future__ import annotations


def parse_index_spec(spec: str | None, max_value: int) -> list[int]:
    """Parse 1-based index spec like '1,3,5-8' into sorted unique indices."""
    if max_value <= 0:
        return []

    if spec is None or not spec.strip():
        return list(range(1, max_value + 1))

    values: set[int] = set()
    for token in spec.split(","):
        part = token.strip()
        if not part:
            continue

        if "-" in part:
            a, b = part.split("-", 1)
            start = int(a.strip())
            end = int(b.strip())
            if start > end:
                start, end = end, start
            for v in range(start, end + 1):
                if 1 <= v <= max_value:
                    values.add(v)
        else:
            v = int(part)
            if 1 <= v <= max_value:
                values.add(v)

    return sorted(values)
