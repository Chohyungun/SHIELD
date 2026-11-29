"""Resolve JSON values to original UTF-8 spans without rewriting the source."""

import json
import re

from .core import parse, require


class JSONLocations:
    def __init__(self, raw):
        self.value = parse(raw, statistics=True)
        text = raw.decode("utf-8")
        decoder = json.JSONDecoder()
        byte_offsets = [0]
        for character in text:
            byte_offsets.append(byte_offsets[-1] + len(character.encode("utf-8")))
        self.locations = {}

        def skip(position):
            while position < len(text) and text[position] in " \t\r\n":
                position += 1
            return position

        def visit(position, value, path):
            start = skip(position)
            if type(value) in (dict, list):
                position = skip(start + 1)
                children = value.items() if type(value) is dict else enumerate(value)
                for index, (key, child) in enumerate(children):
                    if index:
                        require(text[position] == ",", "JSON source delimiter")
                        position = skip(position + 1)
                    if type(value) is dict:
                        parsed_key, position = decoder.raw_decode(text, position)
                        require(parsed_key == key, "JSON source key")
                        position = skip(position)
                        require(text[position] == ":", "JSON source delimiter")
                        position += 1
                    position = skip(visit(position, child, (*path, str(key))))
                require(text[position] == ("}" if type(value) is dict else "]"), "JSON source end")
                end = position + 1
            else:
                _, end = decoder.raw_decode(text, start)
            extent = (byte_offsets[start], byte_offsets[end])
            # Pointer quotes use a decoded string's contents, not its JSON quote marks.
            # Keep the full token too: edits to quotes/escapes can interact with the value.
            span = (
                (byte_offsets[start + 1], byte_offsets[end - 1]) if type(value) is str else extent
            )
            self.locations[path] = (span, extent)
            return end

        require(skip(visit(0, self.value, ())) == len(text), "JSON source trailing bytes")

    def resolve(self, pointer):
        require(type(pointer) is str and (pointer == "" or pointer.startswith("/")), "JSON pointer")
        parts = pointer.split("/")[1:]
        require(all(re.search(r"~(?:[^01]|$)", part) is None for part in parts), "pointer escape")
        parts = [part.replace("~1", "/").replace("~0", "~") for part in parts]
        value = self.value
        for part in parts:
            if type(value) is list:
                require(
                    re.fullmatch(r"0|[1-9][0-9]*", part)
                    and len(part) <= len(str(len(value)))
                    and int(part) < len(value),
                    "pointer index",
                )
                value = value[int(part)]
            else:
                require(type(value) is dict and part in value, "pointer missing")
                value = value[part]
        span, extent = self.locations[tuple(parts)]
        return value, span, extent


def overlaps(first, second):
    """Half-open spans; insertions at a shared boundary need human review as well."""
    a, b = first
    c, d = second
    if a == b:
        return c <= a <= d
    if c == d:
        return a <= c <= b
    return max(a, c) < min(b, d)
