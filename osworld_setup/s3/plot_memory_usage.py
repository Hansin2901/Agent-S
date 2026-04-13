#!/usr/bin/env python3
"""Plot memory usage (RSS and VMS) from per-task memory_metrics.json files."""

import argparse
import glob
import json
import os
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def _safe_ts(sample: dict) -> float | None:
    ts = sample.get("timestamp_unix_sec")
    if ts is not None:
        try:
            return float(ts)
        except Exception:
            return None

    tiso = sample.get("timestamp_iso")
    if not tiso:
        return None

    try:
        return float(datetime.fromisoformat(tiso).timestamp())
    except Exception:
        return None


def collect_series(run_prefix: str) -> dict[str, tuple[list[float], list[float | None], list[float | None]]]:
    rollout_dirs = sorted(glob.glob(f"{run_prefix}_*"))
    rollout_dirs = [d for d in rollout_dirs if os.path.isdir(d) and not d.endswith("_logs")]

    series: dict[str, tuple[list[float], list[float | None], list[float | None]]] = {}
    for rd in rollout_dirs:
        rid = os.path.basename(rd).split("_")[-1]
        files = sorted(
            glob.glob(os.path.join(rd, "memory", "**", "memory_metrics.json"), recursive=True)
        )

        points: list[tuple[float, float | None, float | None]] = []
        for fp in files:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            for sample in data.get("samples", []):
                ts = _safe_ts(sample)
                if ts is None:
                    continue
                points.append((ts, sample.get("rss_mb"), sample.get("vms_mb")))

        points.sort(key=lambda x: x[0])
        if not points:
            continue

        t0 = points[0][0]
        elapsed = [p[0] - t0 for p in points]
        rss = [p[1] for p in points]
        vms = [p[2] for p in points]
        series[rid] = (elapsed, rss, vms)

    return series


def _plot_with_pillow(
    series: dict[str, tuple[list[float], list[float | None], list[float | None]]],
    output_path: str,
    title: str,
) -> None:
    width, height = 1400, 900
    margin_left, margin_right = 90, 40
    margin_top, margin_bottom = 70, 70
    gap = 50
    panel_h = (height - margin_top - margin_bottom - gap) // 2
    panel_w = width - margin_left - margin_right

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    palette = [
        (31, 119, 180),
        (255, 127, 14),
        (44, 160, 44),
        (214, 39, 40),
        (148, 103, 189),
        (140, 86, 75),
    ]

    max_x = 0.0
    for elapsed, _, _ in series.values():
        if elapsed:
            max_x = max(max_x, max(elapsed))
    if max_x <= 0:
        max_x = 1.0

    def draw_panel(
        y_top: int,
        value_index: int,
        y_label: str,
        show_x_axis: bool,
    ) -> None:
        x0, y0 = margin_left, y_top
        x1, y1 = margin_left + panel_w, y_top + panel_h

        all_y: list[float] = []
        for _, rss, vms in series.values():
            vals = rss if value_index == 1 else vms
            all_y.extend([float(v) for v in vals if v is not None])

        if all_y:
            y_min, y_max = min(all_y), max(all_y)
            if y_min == y_max:
                y_max = y_min + 1.0
        else:
            y_min, y_max = 0.0, 1.0

        # Grid and border
        for g in range(6):
            gy = y0 + int((panel_h * g) / 5)
            gx = x0 + int((panel_w * g) / 5)
            draw.line([(x0, gy), (x1, gy)], fill=(235, 235, 235), width=1)
            if show_x_axis:
                draw.line([(gx, y0), (gx, y1)], fill=(235, 235, 235), width=1)
        draw.rectangle([x0, y0, x1, y1], outline=(120, 120, 120), width=1)

        def map_x(x: float) -> int:
            return x0 + int((x / max_x) * panel_w)

        def map_y(y: float) -> int:
            return y1 - int(((y - y_min) / (y_max - y_min)) * panel_h)

        # Tick labels
        draw.text((8, y0), f"{y_max:.1f}", fill=(80, 80, 80), font=font)
        draw.text((8, y1 - 10), f"{y_min:.1f}", fill=(80, 80, 80), font=font)
        draw.text((x0, y0 - 20), y_label, fill=(20, 20, 20), font=font)
        if show_x_axis:
            draw.text((x0, y1 + 10), "Elapsed Time (seconds, per rollout)", fill=(20, 20, 20), font=font)
            draw.text((x1 - 80, y1 + 10), f"{max_x:.0f}s", fill=(80, 80, 80), font=font)

        # Series lines
        for i, (rid, (elapsed, rss, vms)) in enumerate(sorted(series.items(), key=lambda x: x[0])):
            vals = rss if value_index == 1 else vms
            pts = []
            for x, y in zip(elapsed, vals):
                if y is None:
                    continue
                pts.append((map_x(float(x)), map_y(float(y))))
            if len(pts) >= 2:
                draw.line(pts, fill=palette[i % len(palette)], width=2)

    draw.text((margin_left, 20), title, fill=(10, 10, 10), font=font)

    draw_panel(margin_top, 1, "RSS (MB)", show_x_axis=False)
    draw_panel(margin_top + panel_h + gap, 2, "VMS (MB)", show_x_axis=True)

    # Legend
    lx, ly = width - 240, 20
    for i, rid in enumerate(sorted(series.keys())):
        color = palette[i % len(palette)]
        y = ly + i * 16
        draw.rectangle([lx, y + 2, lx + 10, y + 12], fill=color, outline=color)
        draw.text((lx + 16, y), f"rollout_{rid}", fill=(20, 20, 20), font=font)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img.save(output_path, format="PNG")


def plot_series(series: dict[str, tuple[list[float], list[float | None], list[float | None]]], output_path: str, title: str) -> None:
    if not series:
        raise RuntimeError("No memory samples found to plot")
    if plt is not None:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        for rid, (elapsed, rss, vms) in sorted(series.items(), key=lambda x: x[0]):
            axes[0].plot(elapsed, rss, label=f"rollout_{rid}", linewidth=1.6)
            axes[1].plot(elapsed, vms, label=f"rollout_{rid}", linewidth=1.6)

        axes[0].set_title(title)
        axes[0].set_ylabel("RSS (MB)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="best")

        axes[1].set_ylabel("VMS (MB)")
        axes[1].set_xlabel("Elapsed Time (seconds, per rollout)")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=160)
        return

    _plot_with_pillow(series, output_path, title)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot memory usage graph for a run prefix")
    parser.add_argument("--run_prefix", required=True, help="Run prefix without rollout suffix, e.g. results_xxx")
    parser.add_argument("--output", default=None, help="Output PNG path")
    parser.add_argument("--title", default=None, help="Optional chart title")
    args = parser.parse_args()

    output = args.output or f"{args.run_prefix}_logs/memory_usage_graph.png"
    title = args.title or f"VM Memory Usage Over Time ({os.path.basename(args.run_prefix)})"

    series = collect_series(args.run_prefix)
    plot_series(series, output, title)
    print(output)


if __name__ == "__main__":
    main()
