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
            values.update(range(max(1, start), min(max_value, end) + 1))
        else:
            v = int(part)
            if 1 <= v <= max_value:
                values.add(v)

    return sorted(values)


def page_ranges(spec: str | None, total: int) -> list[tuple[int, int]]:
    """Validate inclusive, 1-based intervals and merge adjacent or overlapping runs."""
    import re

    if total < 1:
        raise ValueError("No pages found in this book.")
    if not spec or not spec.strip():
        return [(1, total)]
    ranges = []
    for token in spec.split(","):
        token = token.strip().replace("–", "-").replace("—", "-")
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d*))?", token)
        if not match:
            raise ValueError("Enter page numbers or ranges, for example 3-8,12,20-25.")
        first, last = match.groups()
        start = int(first)
        end = start if last is None else int(last or total)
        if not 1 <= start <= end <= total:
            raise ValueError(f"Invalid page range '{token}'. Use ascending numbers from 1 to {total}.")
        ranges.append((start, end))
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged
