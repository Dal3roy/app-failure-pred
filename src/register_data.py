import json
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Data
from azure.ai.ml.constants import AssetTypes
from azure.identity import InteractiveBrowserCredential

cfg = json.load(open("config.json"))
ml_client = MLClient(
    InteractiveBrowserCredential(),
    subscription_id=cfg["subscription_id"],
    resource_group_name=cfg["resource_group"],
    workspace_name=cfg["workspace"],
)

VERSION = "1"          # bump to "2" when the data changes (iteration 2)

for split in ["train", "test"]:
    asset = Data(
        name=f"job-failure-{split}",
        version=VERSION,
        type=AssetTypes.URI_FILE,
        path=f"data/processed/{split}.csv",
        description=f"Cleaned job-failure data ({split} split), v{VERSION}",
        tags={"source": "CW1 pipeline", "stage": "processed"},
    )
    registered = ml_client.data.create_or_update(asset)
    print("registered:", registered.name, registered.version)

print("\nAll data assets in the workspace:")
for a in ml_client.data.list():
    print(" ", a.name, "latest version:", a.latest_version)