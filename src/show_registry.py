import yaml
from mlflow.tracking import MlflowClient

with open("params.yaml") as f:
    cfg = yaml.safe_load(f)

name = cfg["registry"]["model_name"]
alias = cfg["registry"]["alias"]

client = MlflowClient()
champion = client.get_model_version_by_alias(name, alias)
print(f"Registered model: {name}")
print(f"Alias '{alias}' -> version {champion.version}\n")

for v in sorted(client.search_model_versions(f"name = '{name}'"), key=lambda v: int(v.version)):
    print(f"v{v.version}  run {str(v.run_id)[:8]}  {dict(v.tags)}")
