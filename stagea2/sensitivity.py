"""Prespecified caliper sensitivity, separate from untouched initial CPU outputs."""
from pathlib import Path
from stagea2.analyze import readcsv,write
from stagea2.statistics import matched

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=readcsv(a.out/'TOKEN_METRICS_AND_GAINS_62.csv')
    for r in rows:
        for k in ['structural_proxy','coverage_gap_proxy','baseline_rgb_mse','context_texture_gradient','log_context_mass','log_pixels','effective_gs','relative_gain','delta_G']:r[k]=float(r[k])
    controls=['baseline_rgb_mse','context_texture_gradient','log_context_mass','log_pixels','effective_gs']
    results=[]
    for c in [.5,1.,1.5]:
        results.extend([matched(rows,'structural_proxy','relative_gain',controls+['coverage_gap_proxy'],c),matched(rows,'coverage_gap_proxy','delta_G',controls+['structural_proxy'],c)])
    write(a.out/'MATCHING_SENSITIVITY.json',results)
if __name__=='__main__':main()
