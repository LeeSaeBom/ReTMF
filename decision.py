"""Order quantities and newsvendor cost from the checkpoint forecasts (Section 4.6 of the paper).

For every product the order Q is a function of the checkpoints' forecasts of its total demand over
the forecast horizon, and the realized cost is cu * max(D - Q, 0) + co * max(Q - D, 0) with co = 1
and cu = CR / (1 - CR) for a critical ratio CR. The script reports, per CR, the cost index (the
mean-order policy of the same checkpoints = 100) and the coverage (share of products whose demand
is at or below the order).

Rules that need only the test forecasts:
    mean order                  Q = mean of the checkpoint forecasts
    raw seed quantile           Q = CR-quantile of the checkpoint forecasts
    raw item-level normal       Q = mean + z_CR * sd of the checkpoint forecasts
With --calibration (forecasts of the same checkpoints on the calibration products, the most
recently released 20% of the training products that the calibration checkpoints never saw), the
calibrated rules of the paper are fitted on the calibration products and applied to the test
products:
    global multiplier           Q = a * mean
    global additive             Q = mean + k * mean(sd)
    conformal mean              Q = mean + conformal margin of the mean
    item-level normal           Q = mean + z * sd
    recalibrated seed quantile  Q = b * CR-quantile
    conformal seed quantile     Q = CR-quantile + conformal margin of the quantile

Example (Table 9 of the paper, VISUELLE with 52-week trends):
    python evaluate.py --dataset visuelle --ckpt checkpoints/visuelle_in52_calib --output test.csv
    python evaluate.py --dataset visuelle --ckpt checkpoints/visuelle_in52_calib --split calibration --output calib.csv
    python decision.py --forecasts test.csv --calibration calib.csv
"""
import argparse
from statistics import NormalDist

import numpy as np
import pandas as pd


def totals(path):
    """Per-product totals over the horizon: demand (N,), checkpoint forecasts (S, N), column names."""
    df = pd.read_csv(path)
    keys = [c for c in ('external_code', 'retail') if c in df.columns]
    cols = [c for c in df.columns if c.startswith('forecast_')]
    if not cols:
        raise ValueError(f'{path} has no forecast_<checkpoint> columns; write it with evaluate.py --output')
    g = df.groupby(keys, sort=False)[['sales'] + cols].sum()
    return g['sales'].to_numpy(float), g[cols].to_numpy(float).T, cols


def newsvendor_cost(order, demand, cr):
    cu = cr / (1 - cr)
    return (cu * np.maximum(demand - order, 0) + np.maximum(order - demand, 0)).sum(-1)


def fit(grid, order_of, demand, cr):
    """Grid value whose orders have the lowest newsvendor cost on the calibration products."""
    costs = [newsvendor_cost(order_of(x), demand, cr) for x in grid]
    return grid[int(np.argmin(costs))]


def rules(cr, test, calib=None, calib_demand=None):
    """Order quantities of every rule for one critical ratio. `test` and `calib` hold the
    checkpoint forecasts of the total demand, shape (checkpoints, products)."""
    mean, sd, quantile = test.mean(0), test.std(0), np.quantile(test, cr, axis=0)
    out = {
        'mean order': mean,
        'raw seed quantile': quantile,
        'raw item-level normal': mean + NormalDist().inv_cdf(cr) * sd,
    }
    if calib is None:
        return out
    mean_c, sd_c, quantile_c = calib.mean(0), calib.std(0), np.quantile(calib, cr, axis=0)
    n = calib_demand.size
    level = min((n + 1) * cr / n, 1.0)  # finite-sample conformal level
    a = fit(np.arange(1.0, 3.01, 0.01), lambda x: x * mean_c, calib_demand, cr)
    k = fit(np.arange(0.0, 8.01, 0.05), lambda x: mean_c + x * sd_c.mean(), calib_demand, cr)
    z = fit(np.arange(0.0, 8.01, 0.05), lambda x: mean_c + x * sd_c, calib_demand, cr)
    b = fit(np.arange(0.8, 3.01, 0.01), lambda x: x * quantile_c, calib_demand, cr)
    out[f'global multiplier a={a:.2f}'] = a * mean
    out[f'global additive k={k:.2f}'] = mean + k * sd.mean()
    out['conformal mean'] = mean + np.quantile(calib_demand - mean_c, level)
    out[f'item-level normal z={z:.2f}'] = mean + z * sd
    out[f'recalibrated seed quantile b={b:.2f}'] = b * quantile
    out['conformal seed quantile'] = quantile + np.quantile(calib_demand - quantile_c, level)
    return out


def main(args):
    demand, test, cols = totals(args.forecasts)
    calib = calib_demand = None
    if args.calibration:
        calib_demand, calib, calib_cols = totals(args.calibration)
        if calib_cols != cols:
            raise ValueError('the calibration file must hold the same checkpoints as the test file')
    print(f'{len(cols)} checkpoints: ' + ', '.join(c[len("forecast_"):] for c in cols))
    print(f'{demand.size} test products' + (f', {calib_demand.size} calibration products' if args.calibration else ''))
    for cr in args.cr:
        orders = rules(cr, test, calib, calib_demand)
        base = newsvendor_cost(orders['mean order'], demand, cr)
        fill = np.minimum(orders['mean order'], demand).sum() / demand.sum() * 100
        print(f'\nCR = {cr:.2f}: mean order cost {base:,.0f} (index 100), fill rate {fill:.1f}%')
        print(f'  {"rule":36s}{"cost index":>12s}{"coverage %":>12s}')
        for name, order in orders.items():
            index = newsvendor_cost(order, demand, cr) / base * 100
            coverage = (demand <= order).mean() * 100
            print(f'  {name:36s}{index:12.1f}{coverage:12.1f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--forecasts', required=True, help='CSV written by evaluate.py --output on the test split')
    parser.add_argument('--calibration', default=None,
                        help='CSV written by evaluate.py --split calibration --output with the same checkpoints')
    parser.add_argument('--cr', type=float, nargs='+', default=[0.8, 0.9, 0.95], help='critical ratios')
    main(parser.parse_args())
