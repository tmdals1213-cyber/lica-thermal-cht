from pathlib import Path
import argparse,json
from .model import build
from .runner import run,export_lica_bundle,atomic_json


def main():
    p=argparse.ArgumentParser(description="Prepare or run the LICA thermal extension; SI JSON input")
    sub=p.add_subparsers(dest="command",required=True)
    check=sub.add_parser("inspect");check.add_argument("case",type=Path)
    prep=sub.add_parser("prepare");prep.add_argument("case",type=Path);prep.add_argument("--output",type=Path,required=True)
    prep.add_argument("--length-scale-m",type=float,required=True);prep.add_argument("--time-scale-s",type=float,required=True)
    solve=sub.add_parser("run");solve.add_argument("case",type=Path);solve.add_argument("--output",type=Path,required=True)
    solve.add_argument("--resume",type=Path);solve.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    if args.command=="run": result=run(args.case,args.output,args.resume,args.threads)
    else:
        spec=json.loads(args.case.read_text(encoding="utf-8-sig"));model=build(spec,args.case.parent);result=model.audit
        if args.command=="prepare":
            args.output.mkdir(parents=True,exist_ok=False)
            export_lica_bundle(model,args.output/"thermal_model.bin",args.length_scale_m,args.time_scale_s)
            atomic_json(args.output/"thermal_case.json",spec);atomic_json(args.output/"thermal_preflight.json",result)
            result={**result,"solver_started":False,"requires_matching_lica_flow_case":True}
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":main()
