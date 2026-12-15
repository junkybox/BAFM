"""Launch a BAFM command from any working directory, without installing it."""
import argparse
import runpy
import sys

COMMANDS = ('train', 'large_train', 'runner', 'sweep', 'resume_sweep',
            'report', 'execution_assessment', 'final_assessment',
            'milestone95_report', 'execution_mechanism_study', 'counterfactual_replay',
            'counterfactual_dataset', 'counterfactual_train', 'counterfactual_large',
            'visualize', 'compare_gifs', 'export_results', 'audit_maps')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=COMMANDS)
    args, rest = parser.parse_known_args()
    sys.argv = [f'bafm.{args.command}', *rest]
    runpy.run_module(f'bafm.{args.command}', run_name='__main__')
