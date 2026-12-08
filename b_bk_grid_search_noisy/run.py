"""
Grid search for b and bk at one fixed synaptic or dendritic recall-noise level.
"""

import sys
sys.path.insert(0, '..')


import os
import gc
import argparse
import numpy as np
import jax
import jax.numpy as jnp

from lib import neurons, input_gen, driver, utils

tmp_data_folder = "../tmp_data/"
n_repeat = 6

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--noise-type", choices=("synaptic", "dendritic"), default="dendritic")
parser.add_argument("--noise-level", type=float, default=0.25,
                    help="Fixed nonnegative recall-noise level (default: 0.25).")
parser.add_argument("--coeff", type=float, default=None,
                    help="Shared-axon pool ratio, >= 1; omit for independent inputs.")
parser.add_argument("--capacity-metric", choices=("quantile", "snr"), default="quantile")
parser.add_argument("--snr-threshold", type=float, default=1.0,
                    help="Positive SNR crossing threshold (default: 1).")
args = parser.parse_args()
if not np.isfinite(args.noise_level) or args.noise_level < 0:
    parser.error("--noise-level must be finite and nonnegative")
if args.coeff is not None and (not np.isfinite(args.coeff) or args.coeff < 1):
    parser.error("--coeff must be finite and >= 1; omit it for independent inputs")
if not np.isfinite(args.snr_threshold) or args.snr_threshold <= 0:
    parser.error("--snr-threshold must be finite and positive")

# All rows use the same noise model, noise level, and input correlation.
driver_class = {
    "synaptic": driver.Driver1_NoisyRecall_SynapseNoise,
    "dendritic": driver.Driver1_NoisyRecall_DendriteNoise,
}[args.noise_type]
output_root = tmp_data_folder
if args.capacity_metric == "snr":
    output_root = os.path.join(output_root, "capacity_snr", f"threshold_{args.snr_threshold!r}")
coeff_label = "infty" if args.coeff is None else repr(args.coeff)
output_root = os.path.join(output_root, "noisy", args.noise_type,
                           f"noise_{args.noise_level!r}", f"coeff_{coeff_label}")
print(f"Capacity metric: {args.capacity_metric}; output: {output_root}", flush=True)

bs_size = 9
b_spacing = 0.15

params_list = np.genfromtxt(f"{tmp_data_folder}params_list_tmp.csv", delimiter=',', ndmin=2)
if params_list.shape[1] != 7 or not params_list.size or not np.isfinite(params_list).all():
    raise ValueError("Expected finite rows: nd, ns, bk, bias_center, n, beta, seed.")
n_lines = params_list.shape[0]

old_geometry = None
for line_idx in range(n_lines):
    tmp = params_list[line_idx]
    nd, ns, bk, bias_center, n, beta, seed = tmp
    seed = int(seed)
    nd = int(nd)
    ns = int(ns)
    n = int(n)
    rng = jax.random.PRNGKey(seed)
    print(" ", flush=True)
    print(f"#############Line{line_idx+1}/{n_lines}#####################", flush=True)
    print(f"nd: {nd}; n: {n}; bk: {bk:.3f}", flush=True)

    bs = jnp.linspace(bias_center-b_spacing*(bs_size//2), bias_center+b_spacing*(bs_size//2), bs_size)

    # Noise and correlation are fixed; rebuild when any geometry setting changes.
    rng, subkey = jax.random.split(rng)
    geometry = (nd, ns, n)
    if geometry != old_geometry:
        old_geometry = geometry
        hyper = neurons.HyperConfig1(nd=nd, ns=ns, n=n, b=bias_center, bk=bk, beta=beta) # the values of b, bk, beta here are just placeholders here, they will be overwritten in the hyperD. 
        hyperD = neurons.HyperDynConfig1(b=bias_center, bk=bk, beta=beta)
        neuron = neurons.Neuron_Decay_Int(hyperparameters=hyper)
        # neuron = neurons.Neuron_Decay_NonInt(hyperparameters=hyper)
        if args.coeff is None:
            xs_gen = input_gen.Normal(nd=nd, ns=ns)
        else:
            subkey, subkey2 = jax.random.split(subkey)
            xs_gen = input_gen.Normal_Corr_across_Dendrites(nd=nd, ns=ns, coeff=args.coeff, key=subkey2)
        my_driver = driver_class(neuron=neuron, xs_generator=xs_gen, rng=subkey, noise_level=args.noise_level, hyperD=hyperD, initial_state=None, resample_every=1000, n_tested_patterns=1000)
    else:
        hyperD = neurons.HyperDynConfig1(b=bias_center, bk=bk, beta=beta)
        my_driver.re_init(rng=subkey, hyperD=hyperD, initial_state=None)

    # Run simulation and get results
    capa_list = np.zeros((bs_size, n_repeat))
    for repeat_idx in range(n_repeat):
        print(repeat_idx+1, end='    ', flush=True)
        my_driver.run(
            n_init_steps=10000,
            n_steps_phase1=6000, # 3000 for the quantile metric, 6000 for the SNR metric
            n_steps_phase2=20000,
            n_steps_phase3=10000,
            test_every_phase3=50,
            bs=bs
        )  # no need to re-initialize for different repeats

        capas = utils.capacity(
            my_driver.transient_record, my_driver.steady_record, upper99_s=my_driver.upper99_s,
            metric=args.capacity_metric, snr_threshold=args.snr_threshold,
        )  # (bs_size,)
        capa_list[:, repeat_idx] = capas

    tmp_data = np.zeros((bs_size, 3 + n_repeat))  # (bs_size, 3+n_repeat)
    tmp_data[:, 0] = bs
    tmp_data[:, 1] = bk
    tmp_data[:, 2] = beta
    tmp_data[:, 3:] = capa_list

    folder_path = os.path.join(output_root, f"nd{nd}_ns{ns}")
    os.makedirs(folder_path, exist_ok=True)
    with open(os.path.join(folder_path, f"n{n}.csv"), 'a') as f:
        np.savetxt(f, tmp_data, delimiter=',', fmt=['%.3f', '%.3f', '%.6f']+['%.2f' for _ in range(n_repeat)])

    # Clear memory after each iteration
    my_driver.transient_record = None
    my_driver.steady_record = None
    del tmp_data, capa_list, capas
    gc.collect()
    
    # Periodically clear JAX cache to prevent compilation cache buildup
    if (line_idx + 1) % 20 == 0:
        jax.clear_caches()
