"""Run the CIPHER-QR pipeline (all stages or from a stage), with checkpointing for resume/debugging.

  python run_pipeline.py --profile STANDARD
  python run_pipeline.py --profile SMOKE --no-network
  python run_pipeline.py --profile STANDARD --from-stage stage_ciml      # resume from checkpoint
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "03_SRC"))
warnings.filterwarnings("ignore")

STAGES = ["stage_harmonize", "stage_audit_split", "stage_governance", "stage_features", "stage_baselines", "stage_decoders",
          "stage_cfbench_shortcut", "stage_novelty_plugins", "stage_ciml", "stage_graph", "stage_acquisition_selective",
          "stage_robustness_prevalence", "stage_external", "stage_large_scale", "stage_real_world", "stage_stats_xai_extras",
          "stage_ablations", "stage_finalize", "stage_figures_v14"]


def main():
    import torch
    from cipherqr import decoders as D, pipeline as P
    from cipherqr.experiments import Registry
    ap = argparse.ArgumentParser()
    from cipherqr.config import PROFILES
    ap.add_argument("--profile", default="SMOKE", choices=list(PROFILES))
    ap.add_argument("--no-network", action="store_true", help="skip downloads; use files already in 01_RAW_IMMUTABLE")
    ap.add_argument("--from-stage", default=None, choices=STAGES)
    ap.add_argument("--only", nargs="*", default=None, help="dataset ids to acquire (default: all)")
    a = ap.parse_args()
    ck = ROOT / "06_EXPERIMENTS" / "state_checkpoint.pt"
    if a.from_stage:
        st = torch.load(ck, weights_only=False)
        from cipherqr.config import PROFILES
        st.cfg.profile = PROFILES[st.cfg.profile.name]
        st.reg = Registry(st.cfg.root, st.cfg.profile.name, st.cfg.config_hash())
        st.decoders = D.available_decoders()
        todo = STAGES[STAGES.index(a.from_stage):]
    else:
        st = P.stage_setup(ROOT, a.profile, not a.no_network)
        st = P.stage_acquire(st, a.only)
        todo = STAGES
    for name in todo:
        t = time.perf_counter()
        st = getattr(P, name)(st)
        print(f"== {name} done in {time.perf_counter() - t:.1f}s", flush=True)
        dec, reg = st.decoders, st.reg
        st.decoders, st.reg = None, None
        torch.save(st, ck)
        st.decoders, st.reg = dec, reg


if __name__ == "__main__":
    main()
