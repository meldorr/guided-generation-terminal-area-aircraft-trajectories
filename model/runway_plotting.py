"""The paper's five runway close-ups: random test traffic and matched samples."""
import numpy as np
import warnings
import matplotlib.pyplot as plt
from .plotting import use_style, tracks, save
from .seeding import substream
from .tube import axes, START_M, END_M, HALF_WIDTH_M

# The approved figure's 60 sampled row indices, unchanged across scales.
PAPER_ROWS = [2,68,340,400,401,448,491,508,523,574,592,707,727,884,895,941,952,979,1012,1013,1038,1057,1140,1252,1253,1259,1278,1297,1327,1379,1432,1453,1503,1542,1646,1659,1763,1837,1859,1861,1887,2173,2184,2383,2395,2446,2624,2834,2861,2895,2930,2985,3002,3068,3173,3268,3346,3419,3426,3429]


def runway_figure(samples, recorded, rows, recorded_rates, geometry, out, reference):
    use_style()
    n = min(60, min(len(x) for x in samples.values()))
    selected = np.asarray(PAPER_ROWS) if reference else np.sort(substream(42, "runway/figure/matched").choice(len(samples[0]), n, replace=False))
    recrows = np.sort(substream(42, "paper_figures/stage41/test_subset").choice(len(recorded), 60, replace=False))
    columns = [("recorded test", recorded[recrows], recorded_rates, "#3c3c3c")]
    columns += [(f"scale {s}", samples[s][selected], row, "#1f6fb4") for s, row in zip(samples, rows)]
    fig = plt.figure(figsize=(7.16, 1.95), layout="none")
    fig.set_layout_engine("none")
    width, height = fig.get_size_inches()*72
    side, gap, bottom = 3., 4., 18.
    panel = (width-2*side-4*gap)/5
    thr = np.array(geometry["18C"]["threshold_xy_m"])
    u, v = axes(geometry["18C"]["heading_deg"])
    p0, p1 = thr-START_M*u, thr-END_M*u
    corners = np.array([p0+HALF_WIDTH_M*v,p1+HALF_WIDTH_M*v,p1-HALF_WIDTH_M*v,p0-HALF_WIDTH_M*v,p0+HALF_WIDTH_M*v])/1000
    for col, (title, x, result, colour) in enumerate(columns):
        ax = fig.add_axes([(side+col*(panel+gap))/width, bottom/height, panel/width, panel/height])
        tracks(ax, x[:, :, :2]/1000, colour, lw=.4, alpha=.65)
        for ident, rw in geometry.items():
            t = np.array(rw["threshold_xy_m"])
            direction, _ = axes(rw["heading_deg"])
            end = t+3000*direction
            ax.plot([t[0]/1000,end[0]/1000], [t[1]/1000,end[1]/1000], color="#aaa", lw=1.1,
                    label="nearby runways" if ident == "04" else None)
            if col == 0:
                ax.annotate(ident,t/1000,fontsize=4.6,color="#777",xytext=(2,2),textcoords="offset points")
        ax.plot(corners[:,0], corners[:,1], color="#009e73", lw=1.2, label="passage corridor")
        ax.plot(*(thr/1000),marker="+",ms=7,mew=1.4,color="#333",linestyle="none",label="18C threshold")
        ax.set(xlim=(thr[0]/1000-9,thr[0]/1000+9),ylim=(thr[1]/1000-9,thr[1]/1000+9),xticks=[],yticks=[])
        ax.set_aspect("equal")
        for spine in ax.spines.values():
            spine.set_color("#ccc")
        ax.set_title(f"{title}\npassage {result['ordered_passage']*100:.1f}%, endpoint {result['endpoint_compliance']*100:.1f}%",fontsize=5.6,pad=3)
        if col == 0:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,frameon=False,fontsize=6)
    if not reference:
        fig.text(.5,.99,"New sample set — not the published result",ha="center",va="top",fontsize=6)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        if ax.title.get_window_extent(renderer).y1 > fig.bbox.y1:
            warnings.warn("Runway title exceeds the canvas", stacklevel=2)
    paths = save(fig,out/"runway_passage")
    plt.close(fig)
    return paths
