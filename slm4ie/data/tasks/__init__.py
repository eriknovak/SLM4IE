"""Convert extracted datasets into task-shaped, per-split JSONL.

Everything downstream of extraction that produces benchmark data lives here:

* `config`: the `configs/data/tasks.yaml` loader and the `<task>/<dataset>`
  entries it declares, with their roles, sources, splits and labels.
* `run`: the argv-free `convert_tasks` entry point, the `TaskConverter` ABC,
  the role gate and the split policies.
* `converters`: one backend per task family (`spans`, `sentiment`, `superglue`)
  or per task-native source (`si_nli`, `conllu`, ...), keyed by name in
  `CONVERTERS`.
* `splits`: the per-split output convention shared by every family.
* `tracking`: post-hoc MLflow logging of what each conversion produced.

Every entry names the converter that reads it, so one `convert_tasks` call can
span every family and `tasks.yaml` stays the only place that mapping lives.
"""
