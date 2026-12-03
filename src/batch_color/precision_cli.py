"""Opt-in CLI for whole-SKU high-precision candidates."""
from .precision_pipeline import run_precision_sku, POLICIES


def register_parser(commands):
    p=commands.add_parser('sku-precision',help='浮点两区校色、肤色测量及可选有限修正；生成待确认候选')
    p.add_argument('--dataset-root',required=True)
    p.add_argument('--sku',required=True)
    p.add_argument('--output-root',required=True)
    p.add_argument('--run-name',required=True)
    p.add_argument('--skin-policy',choices=POLICIES,default='observe')
    p.add_argument('--analysis-edge',type=int,default=1200)
    p.add_argument('--strict-quality-exit',action='store_true')


def run_sku_precision(args):
    result=run_precision_sku(dataset_root=args.dataset_root,sku=args.sku,output_root=args.output_root,
            run_name=args.run_name,skin_policy=args.skin_policy,analysis_edge=args.analysis_edge,
            progress=lambda message:print(message,flush=True))
    return 3 if args.strict_quality_exit else 0
