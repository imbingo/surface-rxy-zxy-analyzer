"""Plane comparison at a shared XY reference position."""
import numpy as np


def compare_records(parallel_base, parallel_measure):
    b, m = parallel_base['metrics'], parallel_measure['metrics']
    drx = m['rx'] - b['rx']
    dry = m['ry'] - b['ry']
    ref_x = (float(np.mean(parallel_base['x'])) + float(np.mean(parallel_measure['x']))) / 2.0
    ref_y = (float(np.mean(parallel_base['y'])) + float(np.mean(parallel_measure['y']))) / 2.0
    z_base = b['a'] * ref_x + b['b'] * ref_y + b['c']
    z_measure = m['a'] * ref_x + m['b'] * ref_y + m['c']
    step_height = z_measure - z_base
    estimated = bool(parallel_base.get('metric_quality', {}).get('estimated', False)
                     or parallel_measure.get('metric_quality', {}).get('estimated', False))
    return {
        'drx': float(drx),
        'dry': float(dry),
        'angle': float(np.hypot(drx, dry)),
        'step_height': float(step_height),
        'ref_x': float(ref_x),
        'ref_y': float(ref_y),
        'estimated': estimated,
    }
