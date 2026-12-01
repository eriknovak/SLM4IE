"""Convert extracted datasets into task-shaped, per-split JSONL.

Everything downstream of extraction that produces benchmark data lives here:

* `registry`: the `configs/data/tasks.yaml` loader and the `<task>/<dataset>`
  entries it declares, with their roles, sources, splits and labels.
* `run`: the argv-free `convert_tasks` entry point, the `TaskConverter` ABC
  and its `@register_converter` registry, the role gate and the split policies.
* `converters`: one backend per task family (`spans`, `sentiment`, `superglue`)
  or per task-native source (`si_nli`, `conllu`, ...),
  registered on import.
* `splits`: the per-split output convention shared by every family.
* `tracking`: post-hoc MLflow logging of what each conversion produced.

Every entry names the converter that reads it, so one `convert_tasks` call can
span every family and `tasks.yaml` stays the only place that mapping lives.
"""

from slm4ie.data.tasks.config import (
    EntrySource,
    TaskEntry,
    TasksConfig,
    TasksRoots,
    load_tasks_config,
    resolve_output_dir,
    resolve_source_paths,
)
from slm4ie.data.tasks.run import (
    ConvertContext,
    SplitPolicy,
    TaskConverter,
    TasksSummary,
    assign_hash_split,
    convert_entry,
    convert_tasks,
    get_converter,
    iter_extracted_records,
    label_allow_set,
    register_converter,
    resolve_keys,
    synthesize_id,
    target_splits,
)

__all__ = [
    "ConvertContext",
    "SplitPolicy",
    "TasksSummary",
    "TaskConverter",
    "TaskEntry",
    "EntrySource",
    "TasksConfig",
    "TasksRoots",
    "assign_hash_split",
    "convert_entry",
    "convert_tasks",
    "get_converter",
    "iter_extracted_records",
    "label_allow_set",
    "load_tasks_config",
    "register_converter",
    "resolve_keys",
    "resolve_output_dir",
    "resolve_source_paths",
    "synthesize_id",
    "target_splits",
]
