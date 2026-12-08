"""Starts the perf-gs trainer with its position step scaled. Written and run by vperf-gs.

    python train.py <scale> <the trainer's own arguments>

The trainer moves a splat's centre by a share of the camera path's radius each
step. That suits cameras circling an object. On a walk along a scene the path
is several times longer than the distance to anything the cameras see, the
steps come out that much too large, and splats drift into empty space during
the long run after densification stops. vperf-gs measures both lengths and
works out the scale (src/plan.rs); this applies it.

Only the position learning rate is scaled. The trainer's densify and prune
thresholds, which are also set from the path's radius, keep the true value.
"""

import inspect
import runpy
import sys

scale = float(sys.argv[1])

try:
    from trainer.frontend.schedule import LearningRateSchedule

    build = LearningRateSchedule.__init__
    signature = inspect.signature(build)
    if "extent" not in signature.parameters:
        raise AttributeError("LearningRateSchedule takes no extent")
except (ImportError, AttributeError) as why:
    sys.exit(f"[vperf-gs] this perf-gs has no position step to scale where 87f287f has it ({why}); "
             "pass --step-scale 1 to train without")

applied = []


def scaled(*args, **kwargs):
    bound = signature.bind(*args, **kwargs)
    bound.arguments["extent"] *= scale
    applied.append(bound.arguments["extent"])
    build(*bound.args, **bound.kwargs)


LearningRateSchedule.__init__ = scaled
sys.argv = ["trainer.frontend.app", *sys.argv[2:]]
try:
    runpy.run_module("trainer.frontend.app", run_name="__main__", alter_sys=True)
finally:
    if not applied:
        print("[vperf-gs] warning  the position step was not scaled: the trainer never built its schedule",
              file=sys.stderr, flush=True)
