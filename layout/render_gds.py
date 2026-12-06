# Render clean pictures of a GDS.  Run:  klayout -b -r render_gds.py -rd gds=<file.gds> -rd out=<prefix>
# Removes decap / fill / tap cells (about 330,000 of them in our layout) so the logic and wiring show.
import os, glob
try:
    import pya
    LV = pya.LayoutView
except Exception:
    import klayout.db as pya, klayout.lay as lay
    LV = lay.LayoutView

gds = globals().get("gds") or os.environ["GDS"]
out = globals().get("out") or os.environ.get("OUT", "chip")
lyp = globals().get("lyp") or os.environ.get("LYP", "")
if not lyp:
    c = sorted(glob.glob(os.path.expanduser("~/.ciel/ciel/sky130/versions/*/sky130A/libs.tech/klayout/tech/sky130A.lyp")))
    lyp = c[0] if c else ""

ly = pya.Layout()
ly.read(gds)
top = ly.top_cell()
print("top cell:", top.name, " size um:", round(top.dbbox().width()), "x", round(top.dbbox().height()))
drop = [c.cell_index() for c in ly.each_cell() if any(k in c.name for k in ("decap", "__fill_", "tapvpwrvgnd", "__tap_"))]
print("removing", len(drop), "decap/fill/tap cells")
ly.delete_cells(drop)

# layers: li1 and metals 1-5 with their vias (sky130 numbering)
SHOW_ALL_METAL = {(67, 20), (68, 20), (69, 20), (70, 20), (71, 20), (72, 20)}          # li1, met1 .. met5
SHOW_BLOCKS = SHOW_ALL_METAL | {(65, 20), (66, 20), (64, 20), (67, 44), (68, 44), (69, 44), (70, 44), (71, 44)}  # + diff, poly, nwell, vias

v = LV()                                   # one view for all pictures (the view owns the layout)
v.show_layout(ly, False)
if lyp and os.path.exists(lyp):
    v.load_layer_props(lyp)
v.max_hier()

def render(name, shown, box=None, w=1800, h=1800):
    for lp in v.each_layer():
        lp.visible = (lp.source_layer, lp.source_datatype) in shown
    v.zoom_box(box) if box else v.zoom_fit()
    path = f"{out}_{name}.png"
    v.save_image(path, w, h)
    print("wrote", path)

bb = top.dbbox()
render("1_whole_chip_metals", SHOW_ALL_METAL, None)
cx, cy = bb.center().x, bb.center().y
for name, size in (("2_zoom_200um", 200), ("3_zoom_40um", 40)):
    box = pya.DBox(cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)
    render(name, SHOW_BLOCKS, box)
