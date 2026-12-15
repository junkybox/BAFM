"""Keep experiment output out of the repository's shared runs root."""
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    """Relative project paths always refer to this checkout, never the caller's cwd."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def normalize_args(args):
    for name in ('output', 'config', 'checkpoint', 'dare_checkpoint', 'dataset',
                 'split', 'training', 'sweep', 'run', 'gifs_dir'):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, str(project_path(value)))
    return args


def validate_output(output):
    path = project_path(output).resolve()
    runs = PROJECT_ROOT / 'runs'
    if path == runs or path.parent == runs or path == runs / 'bafm':
        raise ValueError(
            'Use runs/bafm/<category>/<experiment> for B-AFM outputs, e.g. '
            'runs/bafm/training/clean_2gpu_02 or runs/bafm/evaluation/dev_02. '
            'Categories: training, evaluation, validation, visualizations, exports. '
            'Explicit output paths outside runs/ remain supported.'
        )
    return output
