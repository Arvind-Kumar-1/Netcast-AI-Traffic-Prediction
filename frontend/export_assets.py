"""Regenerate browser assets from recorded experiments without running models."""
from pathlib import Path
import json
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    public = ROOT/"frontend/public"
    public.mkdir(parents=True,exist_ok=True)
    (public/"demo.json").write_text((ROOT/"backend/example_request.json").read_text())
    sample = json.loads((public/"demo.json").read_text())
    pd.DataFrame(sample["readings"]).to_csv(public/"sample.csv",index=False)
    sys.path.insert(0,str(ROOT))
    from backend.release import benchmarks
    (public/"benchmarks.json").write_text(json.dumps(benchmarks(ROOT),indent=2))
    print("Exported sample and frozen test benchmarks")


if __name__=="__main__":
    main()
