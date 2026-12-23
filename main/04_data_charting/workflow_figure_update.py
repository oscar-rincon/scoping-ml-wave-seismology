"""Add Web of Science and the 2025 search update to the original workflow figure.

Usage: python workflow_figure_update.py [output.svg]
"""
import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lxml import etree
from matplotlib_venn import venn3

from search_update import DATA, OUTPUT, normal_doi, normal_title, read_csv

SVG = "{http://www.w3.org/2000/svg}"
NS = {"s": "http://www.w3.org/2000/svg"}
FIGS = Path(__file__).resolve().parents[2] / "figures"
CHART_FIGS = Path(__file__).resolve().parent / "figs"
SRC = CHART_FIGS / "scheme_workflow_review_template.svg"
DST = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGS / "scheme_workflow_review_update.svg"

# Database overlaps after restrictions
recs=[]
for db,f in (('OpenAlex','OpenAlex_seismic_waves_both.csv'),('Scopus','Scopus_seismic_waves_both.csv')):
    for r in read_csv(DATA/f): recs.append(dict(db=db,batch='orig',title=r['Title'],doi=normal_doi(r['DOI'])))
for r in json.load(open(OUTPUT/'openalex_2025_records.json')):
    if r['type']!='conference-abstract':
        recs.append(dict(db='OpenAlex',batch='2025',title=r['title'],doi=normal_doi(r['doi'] or '')))
for r in read_csv(OUTPUT/'scopus_2025_export.csv'): recs.append(dict(db='Scopus',batch='2025',title=r['Title'],doi=normal_doi(r['DOI'])))
for r in read_csv(OUTPUT/'wos_record_audit.csv'):
    if r['Retained for merge']=='True': recs.append(dict(db='Web of Science',batch='wos',title=r['Title'],doi=normal_doi(r['DOI'])))
par=list(range(len(recs)))
def f(i):
    while par[i]!=i: par[i]=par[par[i]]; i=par[i]
    return i
# Same DOI, identical title, or same normalized title when a DOI is missing.
# This also merges the original Scopus pair that differs only in capitalization
# (10.1029/2021JB023120), which the original exact-title count of 165 kept twice.
for i,a in enumerate(recs):
    for j in range(i):
        b=recs[j]
        same = (a['title']==b['title']) or (a['doi'] and a['doi']==b['doi']) or ((not a['doi'] or not b['doi']) and normal_title(a['title'])==normal_title(b['title']))
        if same: par[f(i)]=f(j)
groups={}
for i,r in enumerate(recs): groups.setdefault(f(i),set()).add(r['db'])
order=('OpenAlex','Scopus','Web of Science')
m=Counter(' | '.join(d for d in order if d in g) for g in groups.values())
print('union', len(groups), dict(m))
orig={f(i) for i,r in enumerate(recs) if r['batch']=='orig'}
mo=Counter(' | '.join(d for d in order if d in groups[g] and d!='Web of Science') for g in orig)
assert dict(mo) == {'OpenAlex': 57, 'OpenAlex | Scopus': 77, 'Scopus': 30}
N_ORIG, N_ALL = len(orig), len(groups)

tree = etree.parse(str(SRC))
root = tree.getroot()
layer = root.find(".//s:g[@id='layer1']", NS)


def by_id(ident):
    return root.find(f".//*[@id='{ident}']")


def set_vertical_x(path_id, x):
    node = by_id(path_id)
    node.set("d", re.sub(r"^([mM])\s*[-\d.]+,", lambda m: f"{m.group(1)} {x:.4f},", node.get("d")))
    return node


def set_text(text_id, value, x):
    node = by_id(text_id)
    node.set("x", f"{x:.4f}")
    tspan = node.find("s:tspan", NS)
    tspan.set("x", f"{x:.4f}")
    style = tspan.get("style")
    style = re.sub(r"text-anchor:[a-z]+;?", "", style)
    style = re.sub(r"text-align:[a-z]+;?", "", style)
    tspan.set("style", style.rstrip(";") + ";text-align:center;text-anchor:middle")
    tspan.text = value
    return node


def shift_group(group_id, dx):
    node = by_id(group_id)
    values = [float(v) for v in re.findall(r"[-\d.]+", node.get("transform"))]
    values[4] += dx
    node.set("transform", "matrix(" + ",".join(f"{v:.6f}" for v in values) + ")")


# Funnel: three symmetric database columns
OA_X, SC_X, WS_X = 122.5, 139.5, 156.5
for path_id in ("path41", "path37", "path38", "path45", "path52", "path47"):
    set_vertical_x(path_id, OA_X)
scopus_paths = ("path40", "path43", "path44", "path46", "path53", "path54")
for path_id in scopus_paths:
    set_vertical_x(path_id, SC_X)
for path_id in scopus_paths:
    clone = copy.deepcopy(by_id(path_id))
    clone.set("id", path_id + "-wos")
    by_id(path_id).addnext(clone)
    set_vertical_x(path_id + "-wos", WS_X)
by_id("path42").set("d", f"M {WS_X},85.901388 H {OA_X}")
by_id("path51").set("d", f"M {WS_X},121.7607 H {OA_X}")
shift_group("g162", OA_X - 128.4)
shift_group("g160", SC_X - 150.45)

# Totals of the original search and the 2025 update. Before restrictions the
# 2025 counts are the raw OpenAlex records and the unrestricted Scopus export.
# The unrestricted Web of Science export has 94 records. The six records
# missing from the restricted export are not in English.
oa_2025 = json.load(open(OUTPUT / "openalex_2025_records.json"))
wos = read_csv(OUTPUT / "wos_record_audit.csv")
counts = {
    "oa_found": 163 + len(oa_2025),
    "sc_found": 142 + len(read_csv(OUTPUT / "scopus_2025_export_unrestricted.csv")),
    "ws_found": len(pd.read_excel(OUTPUT / "wos_export_unrestricted.xls")),
    "oa_kept": 134 + sum(r["type"] != "conference-abstract" for r in oa_2025),
    "sc_kept": 108 + len(read_csv(OUTPUT / "scopus_2025_export.csv")),
    "ws_kept": sum(r["Retained for merge"] == "True" for r in wos),
    "selected": len(read_csv(OUTPUT / "table1_chart_categories.csv")),
}
print(counts)
set_text("text507-9", str(counts["oa_found"]), OA_X)
set_text("text507-9-5", str(counts["sc_found"]), SC_X)
set_text("text507-9-5-9", str(counts["oa_kept"]), OA_X)
set_text("text507-9-5-9-1", str(counts["sc_kept"]), SC_X)
for source_id, value in (("text507-9-5", str(counts["ws_found"])), ("text507-9-5-9-1", str(counts["ws_kept"]))):
    clone = copy.deepcopy(by_id(source_id))
    clone.set("id", source_id + "-wos")
    for child in clone.iter():
        if child.get("id") and child is not clone:
            child.set("id", child.get("id") + "-wos")
    by_id(source_id).addnext(clone)
    set_text(source_id + "-wos", value, WS_X)
set_text("text507-9-5-9-1-8", str(N_ALL), 139.5)
set_text("text507-9-5-9-1-8-2", str(counts["selected"]), 139.5)

# Vector OpenAlex and Scopus logos replace the masked bitmaps of the original
# figure. scopus_logo.svg is from Wikimedia Commons; openalex_logo.svg is a
# trace of the original 200 x 237 bitmap.
for group_id, use_id, logo_file, width in (("g159", "use159", "scopus_logo.svg", 1200),
                                           ("g161", "use160", "openalex_logo.svg", 200)):
    vector = etree.parse(str(FIGS / logo_file)).getroot()
    use = by_id(use_id)
    replacement = etree.Element(SVG + "g", id=use_id + "-vector")
    box = float(vector.get("viewBox").split()[2])
    replacement.set("transform", use.get("transform") + f" scale({width / box:.6f})")
    for path in vector.iter(SVG + "path"):
        replacement.append(etree.Element(SVG + "path", d=path.get("d"),
                                         style=path.get("style") or f"fill:{path.get('fill')};fill-rule:evenodd"))
    use.addnext(replacement)
    use.getparent().remove(use)
    del by_id(group_id).attrib["mask"]
for ident in ("mask-0", "mask-1", "source-45628", "source-45629", "source-45634", "source-45635"):
    node = by_id(ident)
    node.getparent().remove(node)

# Web of Science wordmark (Wikimedia Commons, public domain, trademarked)
logo = etree.parse(str(FIGS / "web_of_science_logo.svg")).getroot()
logo_width = 17.0
scale = logo_width / 299.99808
logo_group = etree.SubElement(layer, SVG + "g", id="wos-logo")
logo_group.set("transform", f"translate({WS_X - logo_width / 2:.4f},{92.3 - 31.163249 * scale / 2:.4f}) scale({scale:.6f})")
for child in logo:
    if child.tag in (SVG + "g", SVG + "path"):
        logo_group.append(copy.deepcopy(child))
for node in logo_group.iter():
    if node.get("id"):
        node.set("id", "wos-" + node.get("id"))

# Venn: original style extended to three databases
for ident in ("g503-4", "text507-1-8-0-6", "text507-1-8-0-6-2", "path138", "path143"):
    node = by_id(ident)
    node.getparent().remove(node)

subsets = tuple(m[" | ".join(n for n, b in zip(order, bits) if b == "1")]
                for bits in ("100", "010", "110", "001", "101", "011", "111"))
fig, ax = plt.subplots(figsize=(2.2, 2.2))
venn = venn3(subsets=subsets, set_labels=("", "", ""), ax=ax)
colors = {
    "100": ("#b9cbe0", 1.0), "010": ("#d6d6d6", 0.51), "001": ("#a6d8ee", 1.0),
    "110": ("#555555", 0.5), "101": ("#6f93ad", 0.55), "011": ("#9a9a9a", 0.6),
    "111": ("#555555", 0.62),
}
xs, ys, regions = [], [], {}
for region in colors:
    patch = venn.get_patch_by_id(region)
    regions[region] = patch.get_path()
    for polygon in patch.get_path().to_polygons():
        xs.extend(polygon[:, 0])
        ys.extend(polygon[:, 1])
labels = {region: venn.get_label_by_id(region).get_position() for region in colors}
centers = venn.centers
radii = venn.radii
plt.close(fig)

height = 33.0
k = height / (max(ys) - min(ys))
x0, y0 = 48.0, 130.0


def to_layer(x, y):
    return x0 + (x - min(xs)) * k, y0 + (max(ys) - y) * k


venn_group = etree.Element(SVG + "g", id="venn-three-databases")
by_id("path139").addprevious(venn_group)
for region, (color, alpha) in colors.items():
    parts = []
    for vertices, code in regions[region].iter_segments(simplify=False, curves=True):
        points = " ".join("{:.4f},{:.4f}".format(*to_layer(*vertices[i:i + 2])) for i in range(0, len(vertices), 2))
        parts.append({1: "M ", 2: "L ", 3: "Q ", 4: "C ", 79: "Z"}[code] + points)
    d = " ".join(parts)
    etree.SubElement(venn_group, SVG + "path", id=f"venn-{region}", d=d,
                     style=f"fill:{color};fill-opacity:{alpha};stroke:none")

number_style = ("font-size:2.46944px;line-height:1;font-family:'Open Sans';"
                "-inkscape-font-specification:'Open Sans';text-align:center;text-anchor:middle;"
                "fill:#1a1a1a;stroke:none")
for region, value in zip(("100", "010", "110", "001", "101", "011", "111"), subsets):
    x, y = to_layer(*labels[region])
    text = etree.SubElement(venn_group, SVG + "text", id=f"venn-label-{region}",
                            x=f"{x:.4f}", y=f"{y + 0.85:.4f}", style=number_style)
    text.text = str(value)

name_style = number_style.replace("2.46944px", "2.82222px").replace("#1a1a1a", "#000000")
line_style = "fill:none;stroke:#2e5d94;stroke-width:0.400001;stroke-linecap:butt"
(oa_cx, oa_cy), (sc_cx, sc_cy), (ws_cx, ws_cy) = (to_layer(c.x, c.y) for c in centers)
oa_r, sc_r, ws_r = (r * k for r in radii)
for name, (lx, ly), (ax0, ax1), anchor in (
    ("OpenAlex", (oa_cx - oa_r - 11.9, oa_cy + 0.9), (oa_cx - oa_r - 4.4, oa_cx - oa_r), "middle"),
    ("Scopus", (sc_cx + sc_r + 10.4, sc_cy + 0.9), (sc_cx + sc_r, sc_cx + sc_r + 4.0), "middle"),
):
    text = etree.SubElement(venn_group, SVG + "text", x=f"{lx:.4f}", y=f"{ly:.4f}", style=name_style)
    text.text = name
    etree.SubElement(venn_group, SVG + "path", d=f"M {ax0:.4f},{ly - 0.9:.4f} H {ax1:.4f}", style=line_style)
ws_x = ws_cx + ws_r * 0.7071
ws_y = ws_cy + ws_r * 0.7071
etree.SubElement(venn_group, SVG + "path", d=f"M {ws_x:.4f},{ws_y:.4f} l 2.85,2.85", style=line_style)
text = etree.SubElement(venn_group, SVG + "text", x=f"{ws_x + 3.4:.4f}", y=f"{ws_y + 4.2:.4f}",
                        style=name_style.replace("text-align:center;text-anchor:middle", "text-align:start;text-anchor:start"))
text.text = "Web of Science"

# Connector from the database overlap to the merge step
by_id("path139").set("d", f"m {sc_cx + sc_r * 0.6:.4f},{sc_cy - sc_r * 0.8:.4f} L 121.24638,130.95971")

# Lower panels: replace the matplotlib axes with the ones drawn by
# update_charting_plots.py, keeping each panel's position in the figure.
PANELS = CHART_FIGS / "update_2025" / "item_types_and_publications_per_year.svg"
XLINK = "{http://www.w3.org/1999/xlink}href"
new_root = etree.parse(str(PANELS)).getroot()
for node in new_root.iter():
    if not isinstance(node.tag, str):
        continue
    if node.get("id"):
        node.set("id", "u25-" + node.get("id"))
    if node.get(XLINK, "").startswith("#"):
        node.set(XLINK, "#u25-" + node.get(XLINK)[1:])
    if node.get("clip-path"):
        node.set("clip-path", node.get("clip-path").replace("url(#", "url(#u25-"))
root_defs = root.find("s:defs", NS)
for clip in new_root.iter(SVG + "clipPath"):
    root_defs.append(copy.deepcopy(clip))


def rect_corner(group):
    # Axes backgrounds start at their lower-left corner in both files.
    values = re.findall(r"-?[\d.]+", group.find(".//s:path", NS).get("d"))
    return float(values[0]), float(values[1])


for axes in ("axes_1", "axes_2", "axes_3"):
    old = by_id(axes)
    new = new_root.find(f".//*[@id='u25-{axes}']")
    (ox, oy), (nx, ny) = rect_corner(old), rect_corner(new)
    matrix = [float(v) for v in re.findall(r"-?[\d.]+", old.get("transform"))]
    matrix[4] += matrix[0] * (ox - nx)
    matrix[5] += matrix[3] * (oy - ny)
    old.set("transform", "matrix(" + ",".join(f"{v:.6f}" for v in matrix) + ")")
    for child in list(old):
        old.remove(child)
    for child in new:
        old.append(copy.deepcopy(child))

ids = {node.get("id") for node in root.iter() if isinstance(node.tag, str) and node.get("id")}
missing = {node.get(XLINK)[1:] for node in root.iter() if isinstance(node.tag, str)
           and node.get(XLINK, "").startswith("#")} - ids
missing |= {m for node in root.iter() if isinstance(node.tag, str)
            for m in re.findall(r"url\(#([^)]+)\)", node.get("clip-path") or "")} - ids
assert not missing, missing

tree.write(str(DST), xml_declaration=True, encoding="UTF-8", standalone=False)
print("written", DST, "venn box", to_layer(min(xs), max(ys)), to_layer(max(xs), min(ys)))
