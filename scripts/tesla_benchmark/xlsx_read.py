"""Minimal xlsx reader: stdlib zipfile + ElementTree, no openpyxl anywhere.

Cells are placed by their `r` reference, never positionally -- an absent
blank cell shifts every later column otherwise.
"""
import re
import zipfile
import xml.etree.ElementTree as ET

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _col_index(ref):
    letters = re.match(r"([A-Z]+)", ref).group(1)
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def sheets(path):
    """name -> zip member path."""
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        by_id = {r.get("Id"): r.get("Target") for r in rels}
        out = {}
        for sh in wb.iter(f"{NS}sheet"):
            target = by_id[sh.get(f"{RELNS}id")]
            if not target.startswith("xl/"):
                target = "xl/" + target.lstrip("/")
            out[sh.get("name")] = target
        return out


def rows(path, sheet_name):
    """Yield lists of cell strings, blanks filled, placed by `r`."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            sst = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sst.iter(f"{NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{NS}t")))
        member = sheets(path)[sheet_name]
        sheet = ET.fromstring(z.read(member))
        for row in sheet.iter(f"{NS}row"):
            cells = {}
            for c in row.iter(f"{NS}c"):
                ref = c.get("r")
                if ref is None:
                    continue
                idx = _col_index(ref)
                t = c.get("t")
                if t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(f"{NS}t"))
                else:
                    v = c.find(f"{NS}v")
                    val = "" if v is None or v.text is None else v.text
                    if t == "s":
                        val = shared[int(val)]
                cells[idx] = val
            if not cells:
                continue
            width = max(cells) + 1
            yield [cells.get(i, "") for i in range(width)]
