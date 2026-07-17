#!/usr/bin/env python3
"""Regenerate the SPE10 CLRM diagnostic figures from an already-completed
``petlab clrm`` run (e.g. one you kicked off separately, in another
terminal, via ``test_script_clrm.sh`` or ``petlab clrm ...`` directly) --
doesn't touch the run itself. Reads ``config.output_dir``'s saved
``clrm_result.json`` and every stage's posterior/summary output; the only
new work done here is a small prior-baseline simulation (16 quick runs)
the fan charts' "Prior" column needs, since that's never part of a saved
CLRM run.

See ``run_and_plot.py`` for the run-then-plot version, and its module
docstring for what each of the four figures shows.

Usage: ``python3 examples/optimization/spe10/plot_results.py [simulator_path]``
(defaults to ``/usr/bin/flow``).
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from run_and_plot import CONFIG_PATH, plot_all  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
from petlab.config import CLRMConfig  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("simulator", nargs="?", default="/usr/bin/flow")
    args = parser.parse_args()

    config = CLRMConfig.from_json(CONFIG_PATH)
    plot_all(config, args.simulator)


if __name__ == "__main__":
    main()
