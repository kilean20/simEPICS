#!/usr/bin/env python3
"""
Local EPICS Channel Access simulator for pyEPICS testing.

PVs:
  Xk:I_CSET  (writeable setpoint)
  Xk:I_RD    (read-only readback; linear ramp toward target with small bias + noise)
  Yj         (read-only monitors; Y = RandomNN(X_RD) + noise)

Run:
  python sim_ioc.py --nx 50 --ny 5 --seed 0 --ramp-rate 10
  python sim_ioc.py --list-pvs
"""

import sys
import time
import argparse
import numpy as np

from caproto.server import PVGroup, SubGroup, pvproperty, ioc_arg_parser, run


# -----------------------
# Random Neural Net f(x)
# -----------------------
import numpy as np

class RandomNN:
    """
    Feed-forward NN with fixed random weights.
    Calibrated such that if input x ~ N(0,1), output y ~ N(0,1).
    """

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 32, depth: int = 5, seed: int = 0):
        assert in_dim >= 1
        assert out_dim >= 1
        assert hidden >= 1
        assert depth >= 1

        rng = np.random.default_rng(seed)

        # 1. Initialize Weights
        dims = [in_dim] + [hidden] * depth + [out_dim]
        self.weights = []
        
        for d0, d1 in zip(dims[:-1], dims[1:]):
            W = rng.normal(loc=0.0, scale=2 / np.sqrt(d0), size=(d1, d0))
            b = rng.normal(loc=0.0, scale=0.5, size=(d1, 1))
            self.weights.append((W, b))

        # 2. Calibration Step
        # Generate 1024 random samples from N(0,1)
        calibration_samples = 1024
        x_calib = rng.normal(size=(in_dim, calibration_samples))
        
        # Run raw forward pass (without normalization)
        y_raw = self._forward_unnormalized(x_calib)

        # Calculate statistics per output dimension
        # axis=1 aggregates over the batch dimension (samples)
        self.out_mean = np.mean(y_raw, axis=1, keepdims=True)
        self.out_std = np.std(y_raw, axis=1, keepdims=True) + 1e-8 # epsilon for numerical stability

    def _forward_unnormalized(self, x: np.ndarray) -> np.ndarray:
        """Internal helper to run the raw network layers."""
        z = x.astype(np.float64, copy=False)
        
        # Ensure z is at least 2D (features, samples) for consistent broadcasting
        # If input is 1D (features,), reshape to (features, 1)
        if z.ndim == 1:
            z = z[:, np.newaxis]

        for i, (W, b) in enumerate(self.weights):
            z = W @ z + b
            if i < len(self.weights) - 1:
                z = np.tanh(z)
        return z


    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass with normalization.
        y = (raw_output - mu) / sigma
        """
        # Run the raw network
        y_raw = self._forward_unnormalized(x)
        
        # Apply the pre-calculated normalization constants
        y_norm = (y_raw - self.out_mean) / self.out_std
        
        # If original input was 1D, flatten output back to 1D
        if x.ndim == 1:
            return y_norm.flatten()
            
        return y_norm


# -----------------------
# Knob subgroup
# -----------------------
class Knob(PVGroup):
    """One knob: I_CSET (writeable) and I_RD (readback simulation)."""

    I_CSET = pvproperty(value=0.0, dtype=float, record="ao", doc="Current setpoint")
    I_RD = pvproperty(value=0.0, dtype=float, read_only=True, record="ai", doc="Readback")

    def __init__(self, *args, ramp_rate=10.0, dt_rd=0.05,
                 bias_sigma=2e-3, rw_sigma=2e-4, white_sigma=5e-4,
                 seed=0, **kwargs):
        super().__init__(*args, **kwargs)

        self.ramp_rate = float(ramp_rate)
        self.dt_rd = float(dt_rd)

        self.bias_sigma = float(bias_sigma)
        self.rw_sigma = float(rw_sigma)
        self.white_sigma = float(white_sigma)

        # Per-knob RNG (unique stream per prefix)
        # Mix the seed with the subgroup prefix hash for stable-but-distinct streams
        mix = (hash(getattr(self, "prefix", "")) & 0xFFFFFFFF) ^ (seed & 0xFFFFFFFF)
        self.rng = np.random.default_rng(mix)

        self._target = float(self.I_CSET.value)
        self._bias = float(self.rng.normal(0.0, self.bias_sigma))
        self._rw = 0.0  # random-walk state

    @I_CSET.putter
    async def I_CSET(self, instance, value):
        self._target = float(value)
        # new small static bias whenever setpoint changes:
        self._bias = float(self.rng.normal(0.0, self.bias_sigma))
        return value

    @I_RD.startup
    async def I_RD(self, instance, async_lib):
        sleep = async_lib.library.sleep

        while True:
            cur = float(instance.value)
            goal = self._target + self._bias

            # Linear, rate-limited ramp toward goal:
            max_step = self.ramp_rate * self.dt_rd
            err = goal - cur
            step = float(np.clip(err, -max_step, max_step))

            # Small drift + white noise:
            self._rw += float(self.rng.normal(0.0, self.rw_sigma))
            white = float(self.rng.normal(0.0, self.white_sigma))

            new = cur + step + self._rw + white
            await instance.write(value=new)
            await sleep(self.dt_rd)


# -----------------------
# Build IOC class dynamically
# -----------------------
def make_sim_ioc_class(nx: int, ny: int, knob_kwargs: dict):
    attrs = {}

    # Add X1..Xn subgroups
    for k in range(1, nx + 1):
        attrs[f"X{k}"] = SubGroup(Knob, prefix=f"X{k}:", **knob_kwargs)

    # Add Y1..Ym monitor PVs
    for j in range(1, ny + 1):
        attrs[f"Y{j}"] = pvproperty(value=0.0, dtype=float, read_only=True, doc=f"Monitor {j}")

    return type("SimIOC", (PVGroup,), attrs)


def attach_y_startup(ioc_cls, nx: int, ny: int, nn: RandomNN,
                     dt_y: float, y_noise_sigma: float, seed: int):
    rng = np.random.default_rng(seed)

    async def _y_loop(self, instance, async_lib):
        sleep = async_lib.library.sleep

        while True:
            x = np.array(
                [float(getattr(self, f"X{k}").I_RD.value) for k in range(1, nx + 1)],
                dtype=np.float64
            )

            y_base = nn(x)  # shape: (ny,)

            for j in range(1, ny + 1):
                y = float(y_base[j - 1] + rng.normal(0.0, y_noise_sigma))
                await getattr(self, f"Y{j}").write(value=y)

            await sleep(dt_y)

    # Register the loop on Y1 startup (any pvproperty would do)
    getattr(ioc_cls, "Y1").startup(_y_loop)


def parse_custom_args(argv):
    """
    Parse our simulator args, leave the rest for caproto's ioc_arg_parser.
    """
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--nx", type=int, default=6, help="Number of X knobs (X1..Xn).")
    p.add_argument("--ny", type=int, default=3, help="Number of Y monitors (Y1..Ym).")

    p.add_argument("--seed", type=int, default=0, help="Seed for RNG / random NN.")

    p.add_argument("--ramp-rate", type=float, default=10.0, help="Ramp rate (units/sec) for I_RD.")
    p.add_argument("--dt-rd", type=float, default=0.05, help="Readback update period (sec).")
    p.add_argument("--dt-y", type=float, default=0.10, help="Y update period (sec).")

    p.add_argument("--bias-sigma", type=float, default=1e-3, help="Std dev of static bias per setpoint change.")
    p.add_argument("--rw-sigma", type=float, default=1e-4, help="Random-walk step sigma per update.")
    p.add_argument("--white-sigma", type=float, default=1e-4, help="White noise sigma per update.")
    p.add_argument("--y-noise-sigma", type=float, default=1e-2, help="Measurement noise sigma on Y.")

    p.add_argument("--nn-hidden", type=int, default=32, help="Hidden width of random NN.")
    p.add_argument("--nn-depth", type=int, default=2, help="Hidden depth (# hidden layers) of random NN.")

    custom, remaining = p.parse_known_args(argv)
    if custom.nx < 1 or custom.ny < 1:
        raise SystemExit("ERROR: --nx and --ny must be >= 1")
    if custom.dt_rd <= 0 or custom.dt_y <= 0:
        raise SystemExit("ERROR: --dt-rd and --dt-y must be > 0")
    if custom.ramp_rate <= 0:
        raise SystemExit("ERROR: --ramp-rate must be > 0")
    return custom, remaining


def main():
    custom, remaining = parse_custom_args(sys.argv[1:])

    # caproto 1.3.0: no args=..., so fallback to temporarily editing sys.argv
    try:
        # Newer caproto (if ever available in your env)
        ioc_options, run_options = ioc_arg_parser(
            args=remaining,
            default_prefix="",
            desc="Local EPICS CA simulator for pyEPICS testing."
        )
    except TypeError:
        # caproto 1.3.0 path
        old_argv = sys.argv[:]
        sys.argv = [old_argv[0]] + remaining
        try:
            ioc_options, run_options = ioc_arg_parser(
                default_prefix="",
                desc="Local EPICS CA simulator for pyEPICS testing."
            )
        finally:
            sys.argv = old_argv
    # --- end compatibility block ---

    nn = RandomNN(
        in_dim=custom.nx,
        out_dim=custom.ny,
        hidden=custom.nn_hidden,
        depth=custom.nn_depth,
        seed=custom.seed
    )

    knob_kwargs = dict(
        ramp_rate=custom.ramp_rate,
        dt_rd=custom.dt_rd,
        bias_sigma=custom.bias_sigma,
        rw_sigma=custom.rw_sigma,
        white_sigma=custom.white_sigma,
        seed=custom.seed,
    )

    SimIOC = make_sim_ioc_class(custom.nx, custom.ny, knob_kwargs)
    attach_y_startup(
        SimIOC,
        nx=custom.nx,
        ny=custom.ny,
        nn=nn,
        dt_y=custom.dt_y,
        y_noise_sigma=custom.y_noise_sigma,
        seed=custom.seed + 12345,
    )

    ioc = SimIOC(**ioc_options)
    run(ioc.pvdb, **run_options)


if __name__ == "__main__":
    main()
