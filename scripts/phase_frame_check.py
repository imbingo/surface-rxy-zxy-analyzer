"""Local PSI frame diagnostic. No upload, no unwrapping, no height claims."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar

VERSION = '0.2'


def natural_key(path):
    return [int(s) if s.isdigit() else s.lower()
            for s in re.split(r'(\d+)', path.name)]


def read_frames(paths, side=900):
    frames, info = [], []
    original_size = None
    original_mode = None
    target = None
    for i, path in enumerate(paths):
        print(f'Reading {i+1}/{len(paths)}: {path.name}', flush=True)
        with Image.open(path) as im:
            if getattr(im, 'n_frames', 1) != 1:
                raise ValueError('Multi-page input is not supported: ' + path.name)
            if im.width * im.height > 64_000_000:
                raise ValueError('Input exceeds 64 million pixels: ' + path.name)
            if original_size is None:
                original_size, original_mode = im.size, im.mode
                scale = min(1., side / max(im.size))
                target = tuple(max(1, round(v * scale)) for v in im.size)
            if im.size != original_size or im.mode != original_mode:
                raise ValueError(f'{path.name}: size={im.size}, mode={im.mode}; expected size={original_size}, mode={original_mode}. No automatic rotation/resizing.')
            # Decode fully before reducing; never enable truncated-image recovery.
            im.load()
            mode = im.mode
            if mode in ('RGB', 'RGBA', 'P', 'CMYK', 'LA'):
                gray = im.convert('L').convert('F')
            elif mode in ('L', 'I', 'F', '1') or mode.startswith('I;16'):
                gray = im.convert('F')
            else:
                raise ValueError('Unsupported image mode: ' + mode)
            array = np.asarray(gray.resize(target, Image.Resampling.BOX), dtype=np.float32).copy()
            if not np.isfinite(array).all():
                raise ValueError('Non-finite image samples: ' + path.name)
            info.append(dict(frame=path.name, mode=mode, size=list(im.size),
                             sampled_percentiles=np.percentile(array, [0, 1, 50, 99, 100]).tolist()))
            frames.append(array)
    return np.stack(frames), info


def select_regions(preview):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RectangleSelector
    regions = {}
    for name in ('beam', 'reference', 'background'):
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.imshow(preview, cmap='gray', origin='upper')
        ax.set_title(f'Select {name}: drag rectangle, ENTER confirm; S skip')
        chosen = [None]
        def selected(a, b):
            if None not in (a.xdata, a.ydata, b.xdata, b.ydata):
                chosen[0] = [a.xdata, a.ydata, b.xdata, b.ydata]
        selector = RectangleSelector(ax, selected, useblit=False,
                                     button=[1], minspanx=3, minspany=3,
                                     spancoords='pixels', interactive=True)
        def key(event):
            if event.key == 'enter' and chosen[0] is not None:
                chosen[0] = list(selector.extents)
                # RectangleSelector extents order is xmin,xmax,ymin,ymax.
                x0, x1, y0, y1 = chosen[0]
                chosen[0] = [x0, y0, x1, y1]
                plt.close(fig)
            elif event.key in ('s', 'escape'):
                chosen[0] = None
                plt.close(fig)
        fig.canvas.mpl_connect('key_press_event', key)
        plt.show()
        if chosen[0] is not None:
            x0, y0, x1, y1 = chosen[0]
            h, w = preview.shape
            bounds = [max(0, int(np.floor(min(x0, x1)))),
                      max(0, int(np.floor(min(y0, y1)))),
                      min(w, int(np.ceil(max(x0, x1)))),
                      min(h, int(np.ceil(max(y0, y1))))]
            if bounds[2] - bounds[0] >= 2 and bounds[3] - bounds[1] >= 2:
                regions[name] = bounds
    return regions


def samples(stack, bounds, limit=5000):
    x0, y0, x1, y1 = bounds
    a = stack[:, y0:y1, x0:x1].reshape(stack.shape[0], -1)
    indices = np.linspace(0, a.shape[1]-1, min(limit, a.shape[1]), dtype=int)
    return a[:, indices].astype(np.float64)


def design(n, delta):
    t = np.arange(n) * delta
    return np.column_stack([np.ones(n), np.cos(t), np.sin(t)])


def estimate_step(y):
    centered = y - y.mean(axis=0)
    variance = np.mean(centered**2, axis=0)
    threshold = np.percentile(variance, 50)
    good = variance > max(threshold, 1e-12)
    if good.sum() < 10:
        raise ValueError('Too little temporal variation to estimate phase step')
    c = centered[:, good] @ centered[:, good].T
    total = float(np.trace(c))
    n = y.shape[0]
    def loss(d):
        q, _ = np.linalg.qr(design(n, d))
        return max(0., float(total - np.trace(q.T @ c @ q))) / total
    grid = np.linspace(.03, np.pi-.03, 1000)
    losses = np.array([loss(d) for d in grid])
    i = int(losses.argmin())
    fit = minimize_scalar(loss, bounds=(grid[max(0, i-1)], grid[min(len(grid)-1, i+1)]),
                          method='bounded')
    delta = float(fit.x)
    # Other local minima reveal potential frequency ambiguity.
    minima = [j for j in range(1, len(grid)-1)
              if losses[j] <= losses[j-1] and losses[j] <= losses[j+1]]
    candidates = sorted(minima, key=lambda j: losses[j])[:4]
    eig = np.maximum(np.linalg.eigvalsh(c), 0)[::-1]
    return dict(step_rad=delta, step_degrees=float(np.degrees(delta)),
                fitted_cycle_count=float((n-1)*delta/(2*np.pi)),
                calibration_residual_fraction=loss(delta),
                temporal_rank2_energy=float(eig[:2].sum()/eig.sum()),
                boundary_solution=bool(i < 3 or i > len(grid)-4),
                alternative_grid_minima=[dict(degrees=float(np.degrees(grid[j])),
                                              residual_fraction=float(losses[j])) for j in candidates])


def analyze_region(y, delta):
    a = design(y.shape[0], delta)
    coef = np.linalg.lstsq(a, y, rcond=None)[0]
    residual = y-a@coef
    rmse = np.sqrt(np.mean(residual**2, axis=0))
    amp = np.hypot(coef[1], coef[2])
    variance = np.mean((y-y.mean(axis=0))**2, axis=0)
    r2 = 1 - rmse**2/np.maximum(variance, 1e-20)
    variation_floor = max(float(np.median(np.abs(y)))*.002, 1e-8)
    informative = (np.sqrt(variance) > variation_floor) & (amp > variation_floor)
    ratio = rmse/np.maximum(amp, 1e-20)
    modulation = amp/np.maximum(np.abs(coef[0]), 1e-12)
    candidate = informative & (r2 >= .90) & (ratio <= .25)
    def pct(values):
        return np.percentile(values, [10, 50, 90]).tolist() if len(values) else None
    span = max(float(np.percentile(y, 99)-np.percentile(y, 1)), 1e-12)
    return dict(sampled_pixels=int(y.shape[1]),
                temporal_std_p10_p50_p90=pct(np.sqrt(variance)),
                fitted_amplitude_p10_p50_p90=pct(amp),
                informative_fraction=float(informative.mean()),
                r2_informative_p10_p50_p90=pct(r2[informative]),
                residual_over_amplitude_p10_p50_p90=pct(ratio[informative]),
                modulation_p10_p50_p90=pct(modulation[informative]),
                diagnostic_candidate_fraction=float(candidate.mean()),
                first_last_rmse_over_region_span=float(np.sqrt(np.mean((y[0]-y[-1])**2))/span),
                frame_mean=y.mean(axis=1).tolist(),
                frame_std=y.std(axis=1).tolist())


def run_analysis(stack, regions):
    h, w = stack.shape[1:]
    if not regions:
        regions = {'whole_preview': [0, 0, w, h]}
    values = {name: samples(stack, box) for name, box in regions.items()}
    calibration = 'reference' if 'reference' in values else next(iter(values))
    estimate = estimate_step(values[calibration])
    return dict(calibration_region=calibration, phase_step=estimate,
                regions={name: dict(bounds_preview_xyxy=regions[name],
                                    **analyze_region(y, estimate['step_rad']))
                         for name, y in values.items()})


def self_test():
    rng = np.random.default_rng(917)
    n, h, w = 13, 60, 120
    phase = rng.uniform(-np.pi, np.pi, (h, w))
    step = np.pi/6
    data = 100 + 35*np.cos(phase[None]+np.arange(n)[:, None, None]*step)
    data += rng.normal(0, .4, data.shape)
    data[:, :, 80:] = 3 + rng.normal(0, .4, (n, h, 40))
    regions = dict(beam=[0, 0, 40, h], reference=[40, 0, 80, h], background=[80, 0, 120, h])
    result = run_analysis(data, regions)
    assert abs(result['phase_step']['step_degrees']-30) < .2
    assert result['regions']['beam']['diagnostic_candidate_fraction'] > .98
    assert result['regions']['background']['diagnostic_candidate_fraction'] < .1
    # A nonuniform phase sequence should not silently validate the uniform model.
    offsets = np.array([0, .1, -.2, .6, -.4, .7, -.6, .4, -.3, .8, -.5, .3, 0])
    bad = 100 + 35*np.cos(phase[None]+(np.arange(n)*step+offsets)[:, None, None])
    check = run_analysis(bad, dict(reference=[0, 0, 80, h]))
    assert check['phase_step']['calibration_residual_fraction'] > .03
    print('SELF TEST PASSED: uniform step, noise rejection, nonuniform-step warning')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', nargs='?')
    parser.add_argument('--no-gui', action='store_true')
    parser.add_argument('--start-frame', type=int, choices=(0, 1), default=0,
                        help='Use 0..12 (default), or explicitly exclude frame 0 and use 1..12')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.folder:
        folder = Path(args.folder)
    else:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        chosen = filedialog.askdirectory(title='Select folder containing 0.png ... 12.png')
        root.destroy()
        if not chosen:
            return
        folder = Path(chosen)
    paths = sorted((p for p in folder.iterdir() if p.suffix.lower() == '.png'
                    and re.fullmatch(r'\d+', p.stem)
                    and args.start_frame <= int(p.stem) <= 12), key=natural_key)
    expected = list(range(args.start_frame, 13))
    if [int(p.stem) for p in paths] != expected:
        raise ValueError(f'Expected exactly one PNG for each frame {args.start_frame} ... 12')
    if args.start_frame == 1:
        print('Explicitly excluding frame 0; using frames 1..12, with no geometric modifications.', flush=True)
    stack, info = read_frames(paths)
    regions = {} if args.no_gui else select_regions(stack.mean(axis=0))
    report = dict(tool='phase_frame_check', version=VERSION,
                  scope='Sampled intensity-only diagnostic; NOT validated phase/height reconstruction',
                  selected_start_frame=args.start_frame,
                  excluded_frame_numbers=[0] if args.start_frame == 1 else [],
                  warnings=[
                      'No proof that exported frames are raw or free of denoising/gamma processing.',
                      'Uniform phase-step model is an assumption to test, not instrument metadata.',
                      'Phase direction, whole cycles per step and inter-layer height remain ambiguous.',
                      'BOX-downsampled intensity can average tiny holes/fringes; fractions are NOT full-resolution validity.',
                      'No image registration, exposure compensation, unwrapping or height conversion performed.',
                      'Candidate thresholds are heuristic, not instrument acceptance criteria.',
                      'Preview maps/ROIs remain local; report contains filenames and aggregate statistics only.'
                  ], frames=info, preview_shape=list(stack.shape[1:]))
    try:
        report.update(run_analysis(stack, regions))
        estimate = report['phase_step']
        if estimate['boundary_solution'] or estimate['calibration_residual_fraction'] > .10:
            report['warnings'].append('Uniform-step fit is weak/boundary-limited. Do not trust fitted phase step.')
        if not regions:
            report['warnings'].append('No labelled ROIs: cannot draw a beam-specific conclusion.')
        report['status'] = 'diagnostic_complete'
    except Exception as exc:
        report.update(status='insufficient_signal_or_model_failure', analysis_error=str(exc))
    output = Path(args.output) if args.output else folder/'phase_diagnostic_report.txt'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8-sig')
    print('\nSTATUS:', report['status'])
    print('REPORT:', output)
    print('Source images unchanged. No network operations.')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nCancelled; source images unchanged.')
    except Exception as exc:
        print('ERROR:', type(exc).__name__, str(exc))
        sys.exit(1)
