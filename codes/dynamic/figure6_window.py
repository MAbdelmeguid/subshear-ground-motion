"""Preview a receiver-time window for Figure 6 at x/R0 = 40.

Run: python figure6_window.py SCRATCH OUTPUT
Pass --reuse to replot the native time histories already saved in SCRATCH.
Outputs the proposed panels (c,d) and the measurements at each plotted offset.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURE = HERE.parents[1] / "figures" / "figure_05"
COLORS = ["#2d70b7", "#279e84", "#9b59a0"]


def capture(profile, config, path):
    from run_case import run

    station = profile["measured"]["x_over_ell0"]
    heights = np.asarray(profile["receiver_y_over_ell0"])
    dx = 1 / config["n"]
    dt = config["cfl"] * dx / np.sqrt(3)
    num_steps = int(np.ceil(config["t_end"] / dt))
    j_offset = np.rint(heights / dx).astype(int)
    velocity = np.empty((num_steps, len(heights), 2))

    def record(step, time, vx, vy, slip, fault_row):
        i = vx.shape[0] // 2 + round(station / dx)
        j = fault_row + j_offset
        velocity[step, :, 0] = vx[i, j]
        velocity[step, :, 1] = 0.25 * (vy[i-1, j-1] + vy[i, j-1] + vy[i-1, j] + vy[i, j])

    model = run(**dict(config, xseis=[station], ylines=[heights[0]]), record_fields=record)
    i = np.argmin(abs(model["x"] - station))
    np.savez_compressed(path, velocity=velocity, time=(np.arange(num_steps) + 0.5) * dt,
                        heights=heights, tr=model["trup"][i], tdc=model["tdc"][i],
                        R=profile["R_over_ell0"], speed=profile["mean_speed_over_cs"])


def peak_pair(velocity, time, start, end):
    indices = np.flatnonzero((time >= start) & (time <= end))
    picks = indices[np.argmax(np.abs(velocity[indices]), axis=0)]
    peaks = np.abs(velocity[picks, [0, 1]])
    return peaks, picks, peaks[0] / peaks[1]


def measure(profile, records):
    t = records["time"]
    tr, tdc = float(records["tr"]), float(records["tdc"])
    start = tr - (tdc - tr)
    rows = []
    for j, y in enumerate(records["heights"]):
        v = records["velocity"][:, j, :]
        full, idx_full, ratio_full = peak_pair(v, t, t[0], t[-1])
        np.testing.assert_allclose(ratio_full, profile["receiver_peak_ratio"][j], rtol=1e-10)
        offset = y / records["R"]
        if offset > 2:
            continue
        early, idx_early, ratio_early = peak_pair(v, t, start, tdc)
        # c_s = 1 in model units. This later cutoff is a sensitivity test.
        _, _, ratio_later = peak_pair(v, t, start, tdc + y)
        rows.append(dict(case=profile["case"], v_over_cs=float(records["speed"]),
                         y=float(y), y_over_R=float(offset), t_r=tr, t_Dc=tdc, window_start=start,
                         FP_full=full[0], FN_full=full[1], Rpk_full=ratio_full,
                         FP_window=early[0], FN_window=early[1], Rpk_window=ratio_early,
                         t_FP_full=t[idx_full[0]], t_FN_full=t[idx_full[1]],
                         t_FP_window=t[idx_early[0]], t_FN_window=t[idx_early[1]],
                         Rpk_end_plus_y_over_cs=ratio_later))
    return rows


def plot(output, sets, record, example):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import NullFormatter

    with plt.style.context(FIGURE / "manuscript.mplstyle"):
        if not (shutil.which("latex") and shutil.which("dvipng")):
            plt.rcParams["text.usetex"] = False
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.65))
        fig.subplots_adjust(left=.09, right=.978, bottom=.26, top=.86, wspace=.39)
        for ax, title in [(a, "(c)  Dynamic rupture"), (b, "(d)  Outer receiver")]:
            ax.set_title(title, loc="left")
        speed_keys = []
        for rows, color in zip(sets, COLORS):
            x = [row["y_over_R"] for row in rows]
            a.plot(x, [row["Rpk_full"] for row in rows], ls="none", marker="o",
                   mfc="none", mec=color, mew=.8, ms=4)
            a.plot(x, [row["Rpk_window"] for row in rows], color=color, lw=1.1,
                   marker="^", ms=3, markevery=2)
            speed_keys.append(Line2D([], [], color=color, lw=2,
                                      label=rf'$v/c_s={rows[0]["v_over_cs"]:.2f}$'))
        a.axhline(1, color=".45", lw=.8, zorder=0)
        a.set(xscale="log", xlim=(.028, 2.15), ylim=(.35, 2.05),
              xlabel=r"$y/R(x)$", ylabel=r"$\mathcal{R}_{\mathrm{pk}}$ in each window")
        a.set_xticks([.03, .1, .3, 1, 2], labels=["0.03","0.1","0.3","1","2"])
        a.xaxis.set_minor_formatter(NullFormatter())
        a.legend(handles=speed_keys, loc="upper right", handlelength=1.3)

        t = record["time"]
        j = int(np.flatnonzero(record["heights"] == example["y"])[0])
        v = record["velocity"][:, j, :]
        tr, tdc = example["t_r"], example["t_Dc"]
        tau = tdc - tr
        phase = (t - tr) / tau
        shade = "#e5ebee"
        b.axvspan(-1, 1, color=shade, zorder=0)
        b.axvline(0, color=".45", lw=.8, ls=":")
        b.axvline(1, color=".45", lw=.8)
        for component, (name, color) in enumerate([("FP", "#2d70b7"), ("FN", "#ba5c22")]):
            b.plot(phase, v[:,component], color=color, lw=1.65, label=name)
            for metric, symbol, size, fill in [("full", "o", 6.5, "none"), ("window", "^", 4, color)]:
                i = np.searchsorted(t, example[f"t_{name}_{metric}"])
                b.plot(phase[i], v[i,component], marker=symbol, markersize=size,
                       mfc=fill, mec=color, ls="none", zorder=3, mew=1)
        b.set(xlim=(-1.75, phase[-1]), xlabel=r"$(t-t_r)/(t_{D_c}-t_r)$",
              ylabel="Velocity (model units)", ylim=(-.015, .158), xticks=[-1,0,1,2,3,4,5])
        b.legend(loc="upper right", ncol=2, columnspacing=.8, handlelength=1.2)
        b.text(.03, .96, r"$v/c_s=0.56$" + "\n" + r"$y/R=1.91$",
               transform=b.transAxes, va="top", fontsize=9)
        keys = [Line2D([], [], marker="o", mfc="none", mec=".2", ls="none", label="Full record"),
                Line2D([], [], marker="^", color=".2", ls="-", lw=1, ms=4, label="Passage window"),
                Patch(facecolor=shade, label="Time used for passage window")]
        fig.legend(handles=keys, loc="lower center", ncol=3, bbox_to_anchor=(.52,.005),
                   frameon=False, handlelength=1.5, columnspacing=1.4)
        fig.savefig(output / "figure6_passage_panels.pdf")
        fig.savefig(output / "figure6_passage_panels.png", dpi=170)
        plt.close(fig)


def assemble_preview(upper, output):
    # Keep the accepted panels as vectors at their original manuscript width.
    tex = r"""
\pdfhorigin=0pt \pdfvorigin=0pt \nopagenumbers
\pdfximage{upper.pdf}\setbox1=\hbox{\pdfrefximage\pdflastximage}
\pdfximage width \wd1 {lower.pdf}\setbox2=\hbox{\pdfrefximage\pdflastximage}
\dimen0=\wd1
\setbox3=\hbox to\dimen0{\hfil\vbox{\hsize=\dimexpr\dimen0-34bp\relax
  \noindent In (c,d), $t_r$ is the rupture time on the fault at $x/R_0=40$ and $t_{D_c}$ is when slip
  there reaches $D_c$. We take the maximum absolute velocity of each component over the same
  interval, from one local weakening time before $t_r$ through $t_{D_c}$.}\hfil}
\setbox0=\vbox{\offinterlineskip\box1\kern3bp\box2\kern6bp\box3\kern7bp}
\pdfpagewidth=\wd0 \pdfpageheight=\dimexpr\ht0+\dp0\relax
\shipout\box0 \end
"""
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        shutil.copyfile(upper, work / "upper.pdf")
        shutil.copyfile(output / "figure6_passage_panels.pdf", work / "lower.pdf")
        (work / "preview.tex").write_text(tex)
        subprocess.run(["pdftex", "-interaction=batchmode", "-halt-on-error", "preview.tex"],
                       cwd=work, check=True, stdout=subprocess.DEVNULL)
        shutil.copyfile(work / "preview.pdf", output / "figure6_passage_preview.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--original-figure", type=Path, help="Current Figure 6 PDF to place above the proposed panels")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    profiles = json.loads((FIGURE / "data" / "profiles.json").read_text())["scaled"]
    configs = json.loads((HERE / "cases.json").read_text())
    results = []
    for profile in profiles:
        name = profile["case"]
        path = args.scratch / (name + ".npz")
        if not args.reuse:
            capture(profile, configs[name], path)
        with np.load(path) as records:
            results.append(measure(profile, records))
    with (args.output / "figure6_passage_peaks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0][0].keys())
        writer.writeheader()
        for rows in results:
            writer.writerows(rows)
    with np.load(args.scratch / "scaled15.npz") as slow:
        plot(args.output, results, slow, results[0][-1])
    if args.original_figure:
        assemble_preview(args.original_figure, args.output)


if __name__ == "__main__":
    main()
